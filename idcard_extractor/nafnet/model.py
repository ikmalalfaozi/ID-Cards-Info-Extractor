import os.path as osp
import types

import torch
import torch.nn.functional as F
from collections import OrderedDict
from copy import deepcopy

from ..config import get_device
from ..model_store import ensure_model
from .archs import LayerNorm2d, NAFNet, NAFNetLocal, NAFSSR

PRECISIONS = ("fp32", "fp16", "autocast")


class BaseModel:
    """Base model for inference."""

    def __init__(self, opt, device=None):
        """
        Args:
            opt (dict): Options. `num_gpu: 0` in the option file (legacy) still forces CPU.
            device (str, optional): "cpu", "cuda" or None for automatic (argument > $IDCARD_DEVICE > auto).
        """
        self.opt = opt
        if device is None and opt.get('num_gpu', 1) == 0:
            device = 'cpu'
        self.device = torch.device(get_device(device))

    def feed_data(self, data):
        pass

    def model_to_device(self, net):
        """Move the network to the selected device (inference only: no multi-GPU wrappers)."""
        return net.to(self.device)

    def load_network(self, net, load_path, strict=True, param_key='params'):
        """Load network.

        Args:
            load_path (str): The path of networks to be loaded.
            net (nn.Module): Network.
            strict (bool): Whether strictly loaded.
            param_key (str): The parameter key of loaded network. If set to
                None, use the root 'path'.
                Default: 'params'.
        """
        load_net = torch.load(
            load_path, map_location=lambda storage, loc: storage, weights_only=True)
        if param_key is not None:
            load_net = load_net[param_key]
        # remove unnecessary 'module.'
        for k, v in deepcopy(load_net).items():
            if k.startswith('module.'):
                load_net[k[7:]] = v
                load_net.pop(k)
        net.load_state_dict(load_net, strict=strict)


def _layer_norm_fast(self, x):
    # sama dengan LayerNormFunction (variansi bias, normalisasi atas kanal), lewat kernel F.layer_norm pada tata letak NHWC
    return F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],), self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


def patch_fast_layernorm(net):
    """Ganti `forward` tiap LayerNorm2d pada `net` (di tempat) dengan versi `F.layer_norm`. Hanya untuk inferensi."""
    for mod in net.modules():
        if isinstance(mod, LayerNorm2d):
            mod.forward = types.MethodType(_layer_norm_fast, mod)
    return net


def define_network(opt):
    network_type = opt.pop("type")
    if network_type == "NAFNet":
        net = NAFNet(**opt)
    elif network_type == "NAFNetLocal":
        net = NAFNetLocal(**opt)
    elif network_type == "NAFSSR":
        net = NAFSSR(**opt)
    else:
        raise ValueError(f'{network_type} is not found.')

    return net


class ImageRestorationModel(BaseModel):
    def __init__(self, opt, device=None):
        super(ImageRestorationModel, self).__init__(opt, device=device)

        # define network
        self.net_g = define_network(deepcopy(opt['network_g']))
        self.net_g = self.model_to_device(self.net_g)
        self.net_g.eval()

        # load pretrained models: `pretrain_model` (kunci manifest, diunduh/diverifikasi oleh ensure_model)
        # atau `pretrain_network_g` (berkas lokal eksplisit, harus sudah ada)
        path_opt = self.opt['path']
        load_path = path_opt.get('pretrain_network_g', None)
        if not load_path and path_opt.get('pretrain_model'):
            load_path = str(ensure_model(path_opt['pretrain_model']))
        if load_path:
            if not osp.isfile(load_path):
                raise FileNotFoundError(f"Bobot NAFNet tidak ditemukan: {load_path}. "
                                        f"Gunakan `pretrain_model` (kunci manifest) agar diunduh otomatis.")
            self.load_network(self.net_g, load_path,
                              path_opt.get('strict_load_g', True),
                              param_key=path_opt.get('param_key', 'params'))

        self.scale = int(opt['scale'])
        self._optimized = False
        self._precision = "fp32"
        self._channels_last = False

    def optimize(self, precision="fp32", compile=False, channels_last=True, fast_layernorm=True):
        """Percepat inferensi (opt-in; tanpa memanggil metode ini jalur lama tidak berubah sama sekali). Panggil sekali, setelah model dibuat.

        Args:
            precision (str): "fp32" (bawaan), "fp16" (seluruh jaringan setengah-presisi) atau "autocast" (bobot fp32, konvolusi fp16
                lewat `torch.autocast`). "fp16" dan "autocast" hanya untuk CUDA.
            compile (bool): `torch.compile` jaringan (hanya CUDA). Kompilasi pertama 37 sampai 55 detik di T4, dan untuk bentuk
                masukan tetap; bentuk baru memicu kompilasi ulang.
            channels_last (bool): tata letak memori channels_last.
            fast_layernorm (bool): LayerNorm2d lewat `F.layer_norm` (hasil sama, tanpa fungsi autograd khusus).

        Yang sudah diuji (T4, 100 dokumen, margin kesetaraan CER Donut +-0,005; lihat README):
            - NAFNet-SIDD-W32: precision="fp16", compile=True (channels_last, fast_layernorm): 4,2x lebih cepat, setara.
            - NAFNet-REDS-W64: precision="fp32", compile=True: 1,4x, setara.
            - NAFNet-REDS-W64: precision="autocast", compile=True: 4,5x; setara pada blur gerak, belum terbukti setara pada blur rata-rata 7x7.
            - NAFNet-REDS-W64 dengan precision="fp16": keluaran NaN, jangan dipakai.
          Kombinasi lain (SIDD-W64, GoPro, GPU selain T4) belum diuji.
        """
        if precision not in PRECISIONS:
            raise ValueError(f"precision harus salah satu dari {PRECISIONS}, bukan {precision!r}")
        if self._optimized:
            raise RuntimeError("optimize() sudah dipanggil pada model ini")
        if (precision != "fp32" or compile) and self.device.type != "cuda":
            raise ValueError(f"precision={precision!r} dan compile={compile} memerlukan CUDA (device sekarang: {self.device}); "
                             f"fp16 di CPU tidak didukung dan tidak diuji. Pakai precision='fp32', compile=False.")
        if compile and not hasattr(torch, "compile"):
            raise ValueError("compile=True memerlukan torch.compile (torch >= 2.0)")
        if fast_layernorm:
            patch_fast_layernorm(self.net_g)
        if precision == "fp16":
            self.net_g = self.net_g.half()
        if channels_last:
            self.net_g = self.net_g.to(memory_format=torch.channels_last)
        if compile:
            self.net_g = torch.compile(self.net_g)
        self._optimized, self._precision, self._channels_last = True, precision, channels_last
        return self

    def _prepare(self, x):
        if self._precision == "fp16":
            x = x.half()
        if self._channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x

    def feed_data(self, data, is_val=False):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)

    def test(self):
        with torch.no_grad():
            n = len(self.lq)
            outs = []
            m = n
            i = 0
            while i < n:
                j = i + m
                if j >= n:
                    j = n
                if self._optimized:
                    with torch.autocast("cuda", dtype=torch.float16, enabled=self._precision == "autocast"):
                        pred = self.net_g(self._prepare(self.lq[i:j]))
                else:
                    pred = self.net_g(self.lq[i:j])
                if isinstance(pred, list):
                    pred = pred[-1]
                outs.append(pred.detach().float().cpu() if self._optimized else pred.detach().cpu())
                i = j

            self.output = torch.cat(outs, dim=0)

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()
        out_dict['result'] = self.output.detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
        return out_dict
