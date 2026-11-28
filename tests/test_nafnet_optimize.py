"""Opsi optimize() NAFNet: opt-in, jalur bawaan tidak berubah; CPU saja dengan jaringan mungil berbobot acak (tanpa unduhan)."""
import copy

import pytest
import torch

from idcard_extractor.nafnet import model as nm
from idcard_extractor.nafnet.archs import LayerNorm2d
from idcard_extractor.nafnet.model import ImageRestorationModel, patch_fast_layernorm
from idcard_extractor.nafnet.utils import create_model

OPT = {"network_g": {"type": "NAFNet", "width": 8, "enc_blk_nums": [1, 1, 1, 1], "middle_blk_num": 1, "dec_blk_nums": [1, 1, 1, 1]},
       "path": {}, "scale": 1, "num_gpu": 0, "model_type": "ImageRestorationModel"}
CUDA = torch.cuda.is_available()


def make_model(seed=0):
    m = ImageRestorationModel(copy.deepcopy(OPT), device="cpu")
    g = torch.Generator().manual_seed(seed)
    for p in m.net_g.parameters():          # beta/gamma awalnya nol: acak semua supaya LayerNorm ikut berpengaruh
        p.data = torch.randn(p.shape, generator=g) * 0.1
    return m


def run(model, x):
    model.feed_data({"lq": x}); model.test()
    return model.get_current_visuals()["result"]


@pytest.fixture
def x():
    return torch.rand(1, 3, 40, 56, generator=torch.Generator().manual_seed(1))


def test_fast_layernorm_matches_original():
    ln = LayerNorm2d(8, eps=1e-6)
    g = torch.Generator().manual_seed(2)
    ln.weight.data, ln.bias.data = torch.randn(8, generator=g), torch.randn(8, generator=g)
    inp = torch.randn(2, 8, 9, 7, generator=g) * 3 + 1
    ref = ln(inp)
    patch_fast_layernorm(ln)
    assert torch.allclose(ln(inp), ref, atol=1e-5, rtol=1e-5)


def test_default_path_is_unchanged(x):
    m = make_model()
    assert m._optimized is False and not any("forward" in mod.__dict__ for mod in m.net_g.modules() if isinstance(mod, LayerNorm2d))
    with torch.no_grad():
        direct = m.net_g(x)
    assert torch.equal(run(m, x), direct)


def test_optimize_cpu_matches_default(x):
    a, b = make_model(), make_model()
    ref = run(a, x)
    out = run(b.optimize(channels_last=True, fast_layernorm=True), x)
    assert out.shape == ref.shape and out.dtype == ref.dtype == torch.float32 and out.device.type == "cpu"
    assert torch.allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("kw", [{"precision": "fp16"}, {"precision": "autocast"}, {"compile": True}])
def test_cuda_only_options_raise_on_cpu(kw):
    with pytest.raises(ValueError, match="CUDA"):
        make_model().optimize(**kw)


def test_invalid_precision_and_double_call():
    with pytest.raises(ValueError, match="precision"):
        make_model().optimize(precision="bf16")
    m = make_model().optimize()
    with pytest.raises(RuntimeError):
        m.optimize()


def test_create_model_passthrough():
    assert create_model(copy.deepcopy(OPT), device="cpu")._optimized is False
    assert create_model(copy.deepcopy(OPT), device="cpu", optimize={"channels_last": False})._optimized is True
    with pytest.raises(ValueError, match="CUDA"):
        create_model(copy.deepcopy(OPT), device="cpu", optimize={"precision": "fp16"})


@pytest.mark.skipif(not CUDA, reason="memerlukan CUDA (tidak teruji di lingkungan tanpa GPU)")
@pytest.mark.parametrize("precision", ["fp16", "autocast"])
def test_cuda_precision_close_to_fp32(precision, x):
    ref = run(ImageRestorationModel(copy.deepcopy(OPT), device="cuda"), x)
    a = ImageRestorationModel(copy.deepcopy(OPT), device="cuda")
    out = run(a.optimize(precision=precision), x)
    assert out.dtype == torch.float32 and out.device.type == "cpu" and out.shape == ref.shape
    assert torch.isfinite(out).all()
