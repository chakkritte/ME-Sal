"""Adapters for published models with their own code, weights and preprocessing (crop_eval.py --arm zoo, gate_zoo.py).

The model definitions are built with the latency zoo (paper/runs/latency/zoo/zoo.py, vendored official code at pinned
commits; --zoo_dir). The zoo builds random weights; the trained weights are loaded here into the network (`core`).

  fastsal_a  FastSal A, official weights weights/salicon_A.pth (checkpoint key 'student_model', renamed as in the
             official utils.load_weight). Input: PIL image resized with LANCZOS (= the removed Image.ANTIALIAS of
             dataset/utils.read_vgg_img) to 192 x 256, ImageNet mean/std. Output: sigmoid, then the post-processing of
             the official eval.py (cv2 INTER_AREA to 480 x 640, min-max, GaussianBlur 5 x 5 sigma 0, clip to [0, 1]).
  semipkd    Semi-PKD student (EEEA-Net-C2, committed Semi-PKD decoder), checkpoint key 'student'. Input: PIL image
             resized (torchvision Resize, bilinear, antialias) to 288 x 384 (H x W; generate_val.py default img_size),
             ImageNet mean/std. Output: the official forward (sigmoid, 480 x 640, fixed 11 x 11 Gaussian blur).
  semipkd_teacher  Semi-PKD teacher (PKD/models/backbone.EfficientNetB4 of the vendored committed code, timm
             tf_efficientnet_b4.aa_in1k encoder built without downloading weights), checkpoint key 'student' (the
             teacher script saves the raw network, not its EMA copy). Same input and forward as semipkd.

adapter.transform(PIL image) -> normalized tensor; adapter.predict(batch) -> float tensor (B, 480, 640) on the CPU.
"""
import importlib.util
import os
import sys

sys.dont_write_bytecode = True  # never write .pyc into the vendored or read-only source trees

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

DEFAULT_ZOO_DIR = '/mnt/nvme1/proj/2026/ME-Sal/paper/runs/latency/zoo'
DEFAULT_THIRDPARTY = '/mnt/nvme1/proj/2026/ME-Sal/paper/runs/latency/thirdparty'  # vendored official repos
NAMES = ('fastsal_a', 'semipkd', 'semipkd_teacher')
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def _load_zoo(zoo_dir):
    os.environ.setdefault('LATZOO_THIRDPARTY', DEFAULT_THIRDPARTY)
    spec = importlib.util.spec_from_file_location('latzoo_zoo', os.path.join(zoo_dir, 'zoo.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules['latzoo_zoo'] = mod
    spec.loader.exec_module(mod)
    return mod


class _FastSalTransform:
    def __init__(self):
        self.norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __call__(self, img):
        img = img.convert('RGB').resize((256, 192), Image.LANCZOS)
        return self.norm(img)


def _build_semipkd_teacher(zoo):
    import types
    import timm
    root = zoo._repo('semipkd')
    with zoo._vendored([root]):
        bb = importlib.import_module('PKD.models.backbone')
        shim = types.SimpleNamespace(
            create_model=lambda n, pretrained=True, **kw: timm.create_model(n, pretrained=False, **kw))
        with zoo._patched(bb, 'timm', shim):
            core = bb.EfficientNetB4(num_channels=3, train_enc=True, load_weight=1, output_size=(480, 640),
                                     readout='simple')
    return types.SimpleNamespace(core=core)


class ZooAdapter:
    def __init__(self, name, ckpt, device='cuda', zoo_dir=DEFAULT_ZOO_DIR):
        assert name in NAMES, name
        self.name, self.device = name, device
        if name == 'semipkd_teacher':
            wrapper = _build_semipkd_teacher(_load_zoo(zoo_dir))
        else:
            wrapper = _load_zoo(zoo_dir).build(name)
        raw = torch.load(ckpt, map_location='cpu')
        if name == 'fastsal_a':
            sd = {}
            for key, val in raw['student_model'].items():  # official utils.load_weight(remove_decoder=False)
                if ('adaptation_layer.layers.' in key or 'adaptation_layer_e.layers.' in key) and 'conv' in key:
                    n1, n2, n3, n4, n5 = key.split('.')
                    key = '{}.{}.{}.{}.{}'.format(n1, n2, n3, n4[4:], n5)
                sd[key] = val
            self.transform = _FastSalTransform()
        else:
            sd = raw['student']
            self.transform = transforms.Compose([transforms.Resize((288, 384)), transforms.ToTensor(),
                                                 transforms.Normalize(MEAN, STD)])
        wrapper.core.load_state_dict(sd, strict=True)
        self.core = wrapper.core.to(device).eval()

    @torch.no_grad()
    def predict(self, x):
        y = self.core(x.to(self.device)).float()
        if self.name in ('semipkd', 'semipkd_teacher'):
            return (y[:, 0] if y.dim() == 4 else y).cpu()
        p = torch.sigmoid(y)[:, 0].cpu().numpy()
        out = []
        for m in p:  # official eval.py post-processing, at the SALICON size 640 x 480
            m = cv2.resize(m, (640, 480), interpolation=cv2.INTER_AREA)
            rng = m.max() - m.min()
            m = (m - m.min()) / rng if rng > 0 else np.zeros_like(m)
            m = np.clip(cv2.GaussianBlur(m, (5, 5), 0), 0, 1)
            out.append(m)
        return torch.from_numpy(np.stack(out)).float()
