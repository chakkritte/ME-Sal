"""Gate for crop_eval.py --arm zoo: evaluate a published model on the full SALICON validation split (5000 images).

Metrics are those of eval_full.py (loss.py: CC, KLD, NSS, SIM, AUC-Judd, per image, averaged over all images; same
SALICON val loader data.SaliconDataset, GT 480 x 640), with the model's own preprocessing and post-processing
(zoo_models.py). --legacy_bs also reports the per-batch means that a training log would print.

    python gate_zoo.py --zoo semipkd --ckpt model.pt --out_dir eval/gate_semipkd
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch

import data
from loss import auc_judd, cc, kldiv, nss, similarity
from eval_xdata import sha256
from zoo_models import DEFAULT_ZOO_DIR, NAMES, ZooAdapter

parser = argparse.ArgumentParser()
parser.add_argument('--zoo', required=True, choices=NAMES)
parser.add_argument('--ckpt', required=True)
parser.add_argument('--zoo_dir', default=DEFAULT_ZOO_DIR)
parser.add_argument('--dataset_dir', default='data/')
parser.add_argument('--batch_size', default=16, type=int)
parser.add_argument('--no_workers', default=4, type=int)
parser.add_argument('--device', default='cuda')
parser.add_argument('--limit', default=0, type=int)
parser.add_argument('--seed', default=3407, type=int)
parser.add_argument('--legacy_bs', default='', help='comma-separated batch sizes for per-batch means')
parser.add_argument('--out_dir', required=True)
args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

ad = ZooAdapter(args.zoo, args.ckpt, args.device, args.zoo_dir)
dataset = data.SaliconDataset(args.dataset_dir, train=False)
dataset.img_transform_val = ad.transform
n_total = len(dataset) if not args.limit else min(args.limit, len(dataset))
loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, range(n_total)), batch_size=args.batch_size,
                                     shuffle=False, num_workers=args.no_workers)
ids = dataset.img_ids
rows, k, tic = [], 0, time.time()
for img, gt, fixations in loader:
    pred = ad.predict(img)
    for i in range(pred.size(0)):
        p, g, f = pred[i:i + 1], gt[i:i + 1].float(), fixations[i:i + 1].float()
        rows.append({'index': k, 'image': ids[k], 'cc': float(cc(p, g)), 'kld': float(kldiv(p, g)),
                     'nss': float(nss(p, f)), 'sim': float(similarity(p, g)), 'auc': float(auc_judd(p, f))})
        k += 1
os.makedirs(args.out_dir, exist_ok=True)
with open(os.path.join(args.out_dir, 'per_image.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
summary = {'zoo': args.zoo, 'ckpt': os.path.abspath(args.ckpt), 'ckpt_sha256': sha256(args.ckpt),
           'dataset': 'salicon val', 'n_images': len(rows), 'device': args.device, 'seed': args.seed,
           'seconds': round(time.time() - tic, 1)}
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
