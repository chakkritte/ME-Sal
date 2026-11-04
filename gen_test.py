"""Write SALICON test-set saliency maps for the SALICON challenge server (Codabench competition 16940).

The preprocessing is the validation preprocessing of data.SaliconDataset (resize to input_size x input_size, ImageNet
mean/std) and the model runs in eval mode, so the fixed Gaussian blur of the decoder is applied, exactly as in
eval_full.py. The 480 x 640 output is resized to the image size if it differs (all 5,000 test images are 640 x 480).

Each map is scaled by its maximum only (no min subtraction), so the PNG is proportional to the model output and the
sum-normalized metrics (KLD, SIM, IG) see the same distribution as in validation, up to 8-bit quantization.

Example:
    python gen_test.py --model eeeac2_mlp --ckpt /mnt/nvme1/proj/2025/ME-Sal/result/vKD_efb4_mlp_eeeac2_mlp.pt \
        --out_dir runs/salicon_test/mesal
Writes <out_dir>/maps/<image_id>.png, <out_dir>/submission.zip (PNGs at the zip root) and <out_dir>/manifest.json.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import models.backbone as backbone
from models.registry import MODELS

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True, choices=sorted(MODELS))
parser.add_argument('--ckpt', required=True)
parser.add_argument('--key', default='student')
parser.add_argument('--img_dir', default='data/salicon/stimuli/test')
parser.add_argument('--input_size', default=384, type=int)
parser.add_argument('--batch_size', default=16, type=int)
parser.add_argument('--device', default='cuda')
parser.add_argument('--limit', default=0, type=int)
parser.add_argument('--bits', default=8, type=int, choices=[8, 16], help='PNG bit depth (16 keeps the low values that 8 bits round to 0)')
parser.add_argument('--out_dir', required=True)
args = parser.parse_args()

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

model = getattr(backbone, MODELS[args.model])(num_channels=3, train_enc=True, load_weight=1,
                                              output_size=(480, 640), readout='simple')
state = torch.load(args.ckpt, map_location='cpu')
if args.key != 'none':
    state = state[args.key]
model.load_state_dict(state, strict=True)
model = model.to(args.device).eval()

tf = transforms.Compose([transforms.Resize((args.input_size, args.input_size)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
names = sorted(f for f in os.listdir(args.img_dir) if f.lower().endswith('.jpg'))
if args.limit:
    names = names[:args.limit]
map_dir = os.path.join(args.out_dir, 'maps')
os.makedirs(map_dir, exist_ok=True)

tic = time.time()
with torch.no_grad():
    for b in range(0, len(names), args.batch_size):
        batch = names[b:b + args.batch_size]
        imgs = [Image.open(os.path.join(args.img_dir, n)).convert('RGB') for n in batch]
        x = torch.stack([tf(im) for im in imgs]).to(args.device)
        pred = model(x).float()
        for n, im, p in zip(batch, imgs, pred):
            w, h = im.size
            p = p.view(1, 1, *p.shape[-2:])
            if tuple(p.shape[-2:]) != (h, w):
                p = F.interpolate(p, size=(h, w), mode='bilinear', align_corners=False)
            p = p[0, 0].cpu().numpy()
            p = np.clip(p / max(float(p.max()), 1e-12), 0, 1)
            if args.bits == 16:
                Image.fromarray(np.round(p * 65535).astype(np.uint16)).save(os.path.join(map_dir, n[:-4] + '.png'))
            else:
                Image.fromarray(np.round(p * 255).astype(np.uint8)).save(os.path.join(map_dir, n[:-4] + '.png'))
        print(f'{b + len(batch)}/{len(names)}', flush=True)

zip_path = os.path.join(args.out_dir, 'submission.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.write(os.path.join(map_dir, n[:-4] + '.png'), arcname=n[:-4] + '.png')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
json.dump({'model': args.model, 'ckpt': os.path.abspath(args.ckpt), 'ckpt_sha256': sha256(args.ckpt), 'key': args.key,
           'input_size': args.input_size, 'img_dir': os.path.abspath(args.img_dir), 'n_maps': len(names),
           'scaling': f'map / max, {args.bits}-bit', 'zip': os.path.abspath(zip_path), 'zip_sha256': sha256(zip_path),
           'code_commit': commit, 'seconds': round(time.time() - tic, 1)},
          open(os.path.join(args.out_dir, 'manifest.json'), 'w'), indent=1)
print('wrote', zip_path)
