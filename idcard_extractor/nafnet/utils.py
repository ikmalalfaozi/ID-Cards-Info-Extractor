import yaml
from collections import OrderedDict
from pathlib import Path
import cv2
import math
import numpy as np
import torch
from torchvision.utils import make_grid

from .model import ImageRestorationModel


def ordered_yaml():
    """Support OrderedDict for yaml.

    Returns:
        yaml Loader and Dumper.
    """
    try:
        from yaml import CDumper as Dumper
        from yaml import CLoader as Loader
    except ImportError:
        from yaml import Dumper, Loader

    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG

    def dict_representer(dumper, data):
        return dumper.represent_dict(data.items())

    def dict_constructor(loader, node):
        return OrderedDict(loader.construct_pairs(node))

    Dumper.add_representer(OrderedDict, dict_representer)
    Loader.add_constructor(_mapping_tag, dict_constructor)
    return Loader, Dumper


OPTIONS_DIR = Path(__file__).resolve().parent / 'options'


def config_path(name):
    """Path of a YAML option file shipped with the package, e.g. 'NAFNet-GoPro-width32' (the '.yaml' suffix is optional)."""
    name = str(name)
    path = OPTIONS_DIR / (name if name.endswith('.yaml') else name + '.yaml')
    if not path.is_file():
        available = ', '.join(sorted(p.stem for p in OPTIONS_DIR.glob('*.yaml')))
        raise FileNotFoundError(f"Konfigurasi NAFNet '{name}' tidak ada. Tersedia: {available}")
    return path


def parse(opt_path, is_train=False):
    """Parse option file.

    Args:
        opt_path (str): Option file path, or the name of a packaged config (see `config_path`).
        is_train (bool): Indicate whether in training or not. Default: False.

    Returns:
        (dict): Options.
    """
    if not Path(opt_path).is_file():
        opt_path = config_path(opt_path)
    with open(opt_path, mode='r') as f:
        loader, _ = ordered_yaml()
        opt = yaml.load(f, Loader=loader)

    opt['is_train'] = is_train

    return opt


def create_model(opt, device=None, optimize=None):
    """
    Create model.

    Args:
        opt (dict): Configuration. It contains:
            model_type (str): Model type.
        device (str, optional): "cpu", "cuda" or None for automatic (see idcard_extractor.config.get_device).
        optimize (dict, optional): keyword arguments for `ImageRestorationModel.optimize` (opt-in speedups, e.g.
            {"precision": "fp16", "compile": True}); None keeps the original inference path.
    """
    model_type = opt['model_type']
    if model_type == 'ImageRestorationModel':
        model = ImageRestorationModel(opt, device=device)
    else:
        raise ValueError(f'{model_type} is not found.')
    if optimize:
        model.optimize(**optimize)
    return model


def img2tensor(imgs, bgr2rgb=True, float32=True):
    """Numpy array to tensor.

    Args:
        imgs (list[ndarray] | ndarray): Input images.
        bgr2rgb (bool): Whether to change bgr to rgb.
        float32 (bool): Whether to change to float32.

    Returns:
        list[tensor] | tensor: Tensor images. If returned results only have
            one element, just return tensor.
    """

    def _totensor(img, bgr2rgb, float32):
        img = img.astype(np.float32) / 255.
        if img.shape[2] == 3 and bgr2rgb:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = torch.from_numpy(img.transpose(2, 0, 1))
        if float32:
            img = img.float()
        return img

    if isinstance(imgs, list):
        return [_totensor(img, bgr2rgb, float32) for img in imgs]
    else:
        return _totensor(imgs, bgr2rgb, float32)


def tensor2img(tensor, rgb2bgr=True, out_type=np.uint8, min_max=(0, 1)):
    """Convert torch Tensors into image numpy arrays.

    After clamping to [min, max], values will be normalized to [0, 1].

    Args:
        tensor (Tensor or list[Tensor]): Accept shapes:
            1) 4D mini-batch Tensor of shape (B x 3/1 x H x W);
            2) 3D Tensor of shape (3/1 x H x W);
            3) 2D Tensor of shape (H x W).
            Tensor channel should be in RGB order.
        rgb2bgr (bool): Whether to change rgb to bgr.
        out_type (numpy type): output types. If ``np.uint8``, transform outputs
            to uint8 type with range [0, 255]; otherwise, float type with
            range [0, 1]. Default: ``np.uint8``.
        min_max (tuple[int]): min and max values for clamp.

    Returns:
        (Tensor or list): 3D ndarray of shape (H x W x C) OR 2D ndarray of
        shape (H x W). The channel order is BGR.
    """
    if not (torch.is_tensor(tensor) or
            (isinstance(tensor, list)
             and all(torch.is_tensor(t) for t in tensor))):
        raise TypeError(
            f'tensor or list of tensors expected, got {type(tensor)}')

    if torch.is_tensor(tensor):
        tensor = [tensor]
    result = []
    for _tensor in tensor:
        _tensor = _tensor.squeeze(0).float().detach().cpu().clamp_(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])

        n_dim = _tensor.dim()
        if n_dim == 4:
            img_np = make_grid(
                _tensor, nrow=int(math.sqrt(_tensor.size(0))),
                normalize=False).numpy()
            img_np = img_np.transpose(1, 2, 0)
            if rgb2bgr:
                img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 3:
            img_np = _tensor.numpy()
            img_np = img_np.transpose(1, 2, 0)
            if img_np.shape[2] == 1:  # gray image
                img_np = np.squeeze(img_np, axis=2)
            elif img_np.shape[2] == 3:
                if rgb2bgr:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        elif n_dim == 2:
            img_np = _tensor.numpy()
        else:
            raise TypeError('Only support 4D, 3D or 2D tensor. '
                            f'But received with dimension: {n_dim}')
        if out_type == np.uint8:
            # Unlike MATLAB, numpy.unit8() WILL NOT round by default.
            img_np = (img_np * 255.0).round()
        img_np = img_np.astype(out_type)
        result.append(img_np)
    if len(result) == 1:
        result = result[0]
    return result


def single_image_inference(model, img, rgb2bgr=False):
    model.feed_data(data={'lq': img.unsqueeze(dim=0)})
    model.test()
    visuals = model.get_current_visuals()
    sr_img = tensor2img([visuals['result']], rgb2bgr=rgb2bgr)
    return sr_img
