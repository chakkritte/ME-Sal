"""Evaluate a saliency checkpoint on the full validation split, one image at a time.

Every metric (CC, KLD, NSS, SIM, AUC-Judd) is computed per image with the functions of loss.py and averaged over all
images, so the result does not depend on the batch size. (validate() in the training scripts averages per batch and
scores AUC on the first image of each batch only.)

Example:
    python eval_full.py --model eeeac2_mlp --ckpt vKD_efb4_mlp_eeeac2_mlp.pt --dataset salicon --out_dir eval/mesal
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

import data
from loss import auc_judd, cc, kldiv, nss, similarity
import models.backbone as backbone

MODELS = {
    'eeeac2': 'EEEAC2_CNN', 'eeeac2_mlp': 'EEEAC2_MLP', 'eeeac2_tran': 'EEEAC2_Tran',
    'efb0': 'EfficientNet_cnn', 'efb0_mlp': 'EfficientNet_mlp',
    'efb4': 'EfficientNetB4_cnn', 'efb4_mlp': 'EfficientNetB4_mlp', 'efb4_tran': 'EfficientNetB4_Tran',
    'evitb1': 'EfficientViT_B1_CNN', 'evitb1_mlp': 'EfficientViT_B1_MLP',
    'ghostnet': 'GhostNet_CNN', 'ghostnet_mlp': 'GhostNet_MLP', 'ghostnet_tran': 'GhostNet_Tran',
    'mbv3': 'MobileNetV3_CNN', 'mbv3_mlp': 'MobileNetV3_MLP', 'mbv3_tran': 'MobileNetV3_Tran',
    'ofa595': 'OFA595_CNN', 'ofa595_mlp': 'OFA595_MLP', 'ofa595_tran': 'OFA595_Tran',
}
DATASETS = {
    'salicon': ('SaliconDataset', (480, 640)), 'mit1003': ('Mit1003Dataset', (384, 384)),
    'cat2000': ('CAT2000Dataset', (384, 384)), 'pascals': ('PASCALSDataset', (384, 384)),
    'osie': ('OSIEDataset', (384, 384)), 'dutomron': ('DUTOMRONDataset', (384, 384)),
}

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True, choices=sorted(MODELS))
parser.add_argument('--ckpt', required=True)
parser.add_argument('--key', default='student', help="checkpoint key holding the weights ('student', 'teacher', or 'none' for a bare state dict)")
parser.add_argument('--dataset', default='salicon', choices=sorted(DATASETS))
parser.add_argument('--dataset_dir', default='data/')
parser.add_argument('--input_size', default=384, type=int)
parser.add_argument('--batch_size', default=16, type=int)
parser.add_argument('--no_workers', default=4, type=int)
parser.add_argument('--device', default='cuda')
parser.add_argument('--limit', default=0, type=int, help='evaluate only the first N images (for tests)')
parser.add_argument('--seed', default=3407, type=int, help='seeds the AUC-Judd jitter')
parser.add_argument('--out_dir', required=True)
parser.add_argument('--legacy_bs', default='', help='comma-separated batch sizes; also report the values validate() would '
                    'print (per-batch means, AUC of the first image of each batch), to match a checkpoint to its log')
args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

ds_cls, output_size = DATASETS[args.dataset]
model = getattr(backbone, MODELS[args.model])(num_channels=3, train_enc=True, load_weight=1,
                                              output_size=output_size, readout='simple')
state = torch.load(args.ckpt, map_location='cpu')
if args.key != 'none':
    state = state[args.key]
model.load_state_dict(state, strict=True)
model = model.to(args.device).eval()

dataset = getattr(data, ds_cls)(args.dataset_dir, train=False, input_size_h=args.input_size, input_size_w=args.input_size)
n_total = len(dataset) if not args.limit else min(args.limit, len(dataset))
subset = torch.utils.data.Subset(dataset, range(n_total))
loader = torch.utils.data.DataLoader(subset, batch_size=args.batch_size, shuffle=False,
                                     num_workers=args.no_workers, pin_memory=True)
ids = getattr(dataset, 'img_ids', None)

rows, k, tic = [], 0, time.time()
with torch.no_grad():
    for img, gt, fixations in loader:
        pred = model(img.to(args.device)).float().cpu()
        for i in range(pred.size(0)):
            p, g, f = pred[i:i + 1], gt[i:i + 1].float(), fixations[i:i + 1].float()
            rows.append({'index': k, 'image': ids[k] if ids is not None else k,
                         'cc': float(cc(p, g)), 'kld': float(kldiv(p, g)), 'nss': float(nss(p, f)),
                         'sim': float(similarity(p, g)), 'auc': float(auc_judd(p, f))})
            k += 1

os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, 'per_image.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

try:
    commit = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
except OSError:
    commit = ''
summary = {
    'model': args.model, 'ckpt': os.path.abspath(args.ckpt), 'ckpt_sha256': sha256(args.ckpt), 'key': args.key,
    'dataset': args.dataset, 'n_images': len(rows), 'input_size': args.input_size, 'output_size': list(output_size),
    'device': args.device, 'seed': args.seed, 'code_commit': commit, 'seconds': round(time.time() - tic, 1),
}
for m in ('cc', 'kld', 'nss', 'sim', 'auc'):
    v = np.array([r[m] for r in rows], dtype=np.float64)
    summary[m] = float(np.nanmean(v))
    summary[m + '_std'] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
    summary[m + '_nan'] = int(np.isnan(v).sum())
for bs in [int(b) for b in args.legacy_bs.split(',') if b]:
    batches = [rows[i:i + bs] for i in range(0, len(rows), bs)]
    legacy = {m: float(np.mean([np.mean([r[m] for r in b]) for b in batches])) for m in ('cc', 'kld', 'nss', 'sim')}
    legacy['auc'] = float(np.mean([b[0]['auc'] for b in batches]))
    summary[f'legacy_bs{bs}'] = legacy
with open(os.path.join(args.out_dir, 'summary.json'), 'w') as fh:
    json.dump(summary, fh, indent=2)
print(json.dumps({m: round(summary[m], 5) for m in ('cc', 'kld', 'nss', 'sim', 'auc')}), f"n={len(rows)}", f"{summary['seconds']}s")
