"""Zero-shot cross-dataset evaluation at the native resolution of each dataset's ground truth.

The model sees each image resized to input_size x input_size with ImageNet normalization, as in SALICON training, and
predicts at its training output size (480 x 640 by default, which also fixes the scale of the decoder's Gaussian blur).
The prediction is resized bilinearly to the size of the image's ground truth. Every metric (CC, KLD, NSS, SIM,
AUC-Judd of loss.py) is computed per image and averaged over ALL images of the dataset: nothing is trained on these
datasets, so there is no train/validation split.

Ground truth, read at native resolution:
  mit1003    stimuli/*.jpeg, saliency/*_fixMap.jpg, fixations/*_fixPts.jpg (JPEG; fixation = pixel > 127)
  cat2000    stimuli/<category>/*.jpg, saliency/<category>/*.jpg, fixations/<category>/*.mat ('fixLocs', binary)
  osie, pascals, dutomron
             stimuli/*.jpg, saliency/*.png, fixations/*.png (0/255; fixation = pixel > 127)
The loaders of data.py are not used here. They were written for fine-tuning on these datasets: they normalize with
mean/std 0.5, resize the ground truth to 384 x 384, and binarize bilinearly downsampled fixation maps at > 0.5 (of 255),
which drops isolated fixations and, for the MIT1003 JPEGs, counts compression ringing as fixations.

Example:
    python eval_xdata.py --model eeeac2_mlp --ckpt vKD_efb4_mlp_eeeac2_mlp.pt --dataset mit1003 --out_dir eval/x_mit
Writes <out_dir>/summary.json and <out_dir>/per_image.csv.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import io
from torchvision import transforms

from loss import auc_judd, cc, kldiv, nss, similarity
import models.backbone as backbone
from models.registry import MODELS

DATASETS = ('mit1003', 'cat2000', 'osie', 'pascals', 'dutomron')
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.mat')


def list_files(root):
    """{relative path without extension and without _fixMap/_fixPts: full path} for every image or .mat under root."""
    out = {}
    for sub, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(IMAGE_EXT):
                continue
            key = os.path.splitext(os.path.relpath(os.path.join(sub, f), root))[0]
            for suffix in ('_fixMap', '_fixPts'):
                if key.endswith(suffix):
                    key = key[:-len(suffix)]
            assert key not in out, f'two files for {key} under {root}'
            out[key] = os.path.join(sub, f)
    return out


class NativeFixationDataset(torch.utils.data.Dataset):
    """Returns (image 3 x S x S, saliency H x W in [0, 1], fixations H x W in {0, 1}, key) at native GT size H x W."""

    def __init__(self, root, name, input_size=384):
        base = os.path.join(root, name)
        self.x, self.y, self.f = (list_files(os.path.join(base, d)) for d in ('stimuli', 'saliency', 'fixations'))
        assert set(self.x) == set(self.y) == set(self.f), f'{name}: stimuli, saliency and fixations do not match'
        self.ids = sorted(self.x)
        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        key = self.ids[idx]
        img = Image.open(self.x[key]).convert('RGB')
        sal = np.asarray(Image.open(self.y[key]).convert('L'), dtype=np.float32) / 255.0
        if self.f[key].endswith('.mat'):
            fix = np.ascontiguousarray(io.loadmat(self.f[key])['fixLocs'] > 0)  # MATLAB arrays are column-major
        else:
            fix = np.asarray(Image.open(self.f[key]).convert('L')) > 127
        assert sal.shape == fix.shape, f'{key}: saliency {sal.shape} vs fixations {fix.shape}'
        return (self.transform(img), torch.from_numpy(sal), torch.from_numpy(fix.astype(np.float32)), key,
                img.size[1], img.size[0])


def collate(batch):
    imgs, sals, fixs, keys, hs, ws = zip(*batch)
    return torch.stack(imgs), list(sals), list(fixs), list(keys), list(hs), list(ws)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=sorted(MODELS))
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--key', default='student', help="checkpoint key ('student', 'teacher', or 'none')")
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--dataset_dir', default='data/')
    parser.add_argument('--input_size', default=384, type=int)
    parser.add_argument('--output_size', default='480,640', help='model output size H,W before resizing to the GT')
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--no_workers', default=4, type=int)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit', default=0, type=int, help='evaluate only the first N images (for tests)')
    parser.add_argument('--seed', default=3407, type=int, help='seeds the AUC-Judd jitter')
    parser.add_argument('--out_dir', required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    output_size = tuple(int(v) for v in args.output_size.split(','))
    model = getattr(backbone, MODELS[args.model])(num_channels=3, train_enc=True, load_weight=1,
                                                  output_size=output_size, readout='simple')
    state = torch.load(args.ckpt, map_location='cpu')
    if args.key != 'none':
        state = state[args.key]
    model.load_state_dict(state, strict=True)
    model = model.to(args.device).eval()

    dataset = NativeFixationDataset(args.dataset_dir, args.dataset, input_size=args.input_size)
    n_total = len(dataset) if not args.limit else min(args.limit, len(dataset))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, range(n_total)), batch_size=args.batch_size,
                                         shuffle=False, num_workers=args.no_workers, collate_fn=collate)

    rows, tic = [], time.time()
    with torch.no_grad():
        for img, sals, fixs, keys, hs, ws in loader:
            pred = model(img.to(args.device)).float().cpu()  # B x H_out x W_out
            for i, key in enumerate(keys):
                g, f = sals[i].unsqueeze(0), fixs[i].unsqueeze(0)
                p = F.interpolate(pred[i:i + 1].unsqueeze(1), size=g.shape[1:], mode='bilinear',
                                  align_corners=False)[:, 0]
                rows.append({'index': len(rows), 'image': key, 'img_h': hs[i], 'img_w': ws[i],
                             'gt_h': g.shape[1], 'gt_w': g.shape[2], 'n_fix': int(f.sum()),
                             'cc': float(cc(p, g)), 'kld': float(kldiv(p, g)), 'nss': float(nss(p, f)),
                             'sim': float(similarity(p, g)), 'auc': float(auc_judd(p, f))})

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'per_image.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        commit = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short',
                                 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ''
    summary = {
        'model': args.model, 'ckpt': os.path.abspath(args.ckpt), 'ckpt_sha256': sha256(args.ckpt), 'key': args.key,
        'dataset': args.dataset, 'protocol': 'native-resolution zero-shot (eval_xdata.py)', 'n_images': len(rows),
        'input_size': args.input_size, 'output_size': list(output_size), 'device': args.device, 'seed': args.seed,
        'code_commit': commit, 'seconds': round(time.time() - tic, 1),
        'n_img_gt_size_mismatch': sum((r['img_h'], r['img_w']) != (r['gt_h'], r['gt_w']) for r in rows),
    }
    for m in ('cc', 'kld', 'nss', 'sim', 'auc'):
        v = np.array([r[m] for r in rows], dtype=np.float64)
        summary[m] = float(np.nanmean(v))
        summary[m + '_std'] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
        summary[m + '_nan'] = int(np.isnan(v).sum())
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({m: round(summary[m], 5) for m in ('cc', 'kld', 'nss', 'sim', 'auc')}), f"n={len(rows)}",
          f"{summary['seconds']}s")


if __name__ == '__main__':
    main()
