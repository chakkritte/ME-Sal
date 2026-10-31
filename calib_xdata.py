"""Zero-shot evaluation after per-dataset calibration: does a model's cross-dataset lead survive fitting its blur,
contrast and center-bias weight to each dataset?

Kummerer et al. (ICCV 2025) find that much of the cross-dataset gap of saliency models is dataset bias (center bias,
scale, spread). This script gives every model the same small calibration family, fitted per dataset on half of the
images and scored on the other half.

The model sees the image as in eval_xdata.py (resized to input_size, ImageNet normalization) and predicts at 480 x 640.
Everything below is computed at a working resolution with the image's aspect ratio and long side --work_long (320):
the prediction and the ground-truth saliency map are area-resized to it, and the fixations of the cached fixation
table (unique native pixels) are placed by their normalized coordinates, so fixations that share a working pixel are
all counted.

Calibration family, with s the prediction scaled to max 1 and b the leave-one-out center bias of eval_xdata.py:
    p = (1 - w) * N(blur_sigma(s) ** gamma) + w * b,      N(.) normalizes to sum 1
on the grid SIGMAS (working pixels) x GAMMAS x WEIGHTS. Every image is scored at every grid point:
    cc    Pearson correlation of p with the ground-truth map (from moments, exact)
    ig    mean over fixations of log2(eps + p) - log2(eps + b), bits per fixation
    sauc  shuffled AUC of eval_xdata.py, for w = 0 only (gamma does not change it), so per sigma
The raw scores are the grid point sigma = 0, gamma = 1, w = 0. Two-fold cross-fitting: the images with even index get
the grid point with the best mean score over the odd images, and vice versa, separately for each metric.

Example:
    python calib_xdata.py --model eeeac2_mlp --ckpt vKD_efb4_mlp_eeeac2_mlp.pt --dataset mit1003 --out_dir calib/mit
Writes <out_dir>/summary.json, <out_dir>/per_image.csv and <out_dir>/grid.npz (all grid scores, for refitting).
"""
import argparse
import csv
import json
import math
import os
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

import models.backbone as backbone
from eval_xdata import (DATASETS, EPS, FixationStats, NativeFixationDataset, collate, fixation_table, roc_auc,
                        sha256)
from models.registry import MODELS

SIGMAS = (0, 1, 2, 3, 4, 6, 8, 11, 16, 22, 32)                         # Gaussian sigma, working pixels
GAMMAS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)          # exponent on the max-normalized map
WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)     # center-bias share
RAW = (SIGMAS.index(0), GAMMAS.index(1.0), WEIGHTS.index(0.0))


def working_size(h, w, long_side):
    if w >= h:
        return max(1, round(long_side * h / w)), long_side
    return long_side, max(1, round(long_side * w / h))


def blur(x, sigma):
    """x: H x W tensor. Separable Gaussian blur with replicate padding; sigma = 0 returns x."""
    if sigma == 0:
        return x
    r = int(math.ceil(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) / sigma) ** 2)
    k = k / k.sum()
    y = F.pad(x[None, None], (r, r, r, r), mode='replicate')
    y = F.conv2d(y, k.view(1, 1, 1, -1))
    return F.conv2d(y, k.view(1, 1, -1, 1))[0, 0]


def grid_scores(s, g, b, fix, neg):
    """s: prediction, g: ground-truth map, b: center bias (sum 1), all H x W float64 on one device.
    fix, neg: (rows, cols) index tensors of the fixations and of the sAUC negatives.
    Returns cc and ig as len(SIGMAS) x len(GAMMAS) x len(WEIGHTS) and sauc as len(SIGMAS) numpy arrays."""
    blurred = torch.stack([blur(s, sg) for sg in SIGMAS])                             # S x H x W
    blurred = blurred / blurred.flatten(1).amax(1).clamp_min(EPS)[:, None, None]
    gam = torch.tensor(GAMMAS, dtype=s.dtype, device=s.device)
    q = blurred[:, None].clamp_min(0) ** gam[None, :, None, None]                     # S x G x H x W
    q = q / q.flatten(2).sum(2).clamp_min(EPS)[..., None, None]
    w = torch.tensor(WEIGHTS, dtype=s.dtype, device=s.device)

    # CC of p = (1 - w) q + w b with g, from the moments of q, b and g (exact; p is never formed)
    qf, bf, gf = q.flatten(2), b.flatten(), g.flatten()
    qc, bc, gc = qf - qf.mean(2, keepdim=True), bf - bf.mean(), gf - gf.mean()
    var_q, cov_qg, cov_qb = (qc * qc).sum(2), (qc * gc).sum(2), (qc * bc).sum(2)      # S x G
    var_b, cov_bg, var_g = (bc * bc).sum(), (bc * gc).sum(), (gc * gc).sum()
    a = (1 - w)[None, None]
    cov = a * cov_qg[..., None] + w * cov_bg
    var = a ** 2 * var_q[..., None] + w ** 2 * var_b + 2 * a * w * cov_qb[..., None]
    cc = cov / torch.sqrt(var.clamp_min(1e-300) * var_g.clamp_min(1e-300))

    q_fix, b_fix = q[:, :, fix[0], fix[1]], b[fix[0], fix[1]]                         # S x G x F, F
    p_fix = a[..., None] * q_fix[:, :, None] + w[:, None] * b_fix                     # S x G x W x F
    ig = (torch.log2(EPS + p_fix) - torch.log2(EPS + b_fix)).mean(-1)

    q1 = q[:, GAMMAS.index(1.0)].cpu().numpy()
    fr, fc, nr, nc = (t.cpu().numpy() for t in (*fix, *neg))
    sauc = np.array([roc_auc(m[fr, fc], m[nr, nc]) for m in q1])
    return cc.cpu().numpy(), ig.cpu().numpy(), sauc


def cross_fit(scores, fold):
    """scores: N x grid... per-image scores; fold: N array of 0/1. Returns (per-image calibrated score, chosen grid
    index for fold 0 and fold 1). Fold k is scored with the grid point that maximizes the mean over the other fold."""
    out, chosen = np.empty(len(scores)), []
    for k in (0, 1):
        fit = np.nanmean(scores[fold != k], axis=0)
        best = np.unravel_index(np.nanargmax(fit), fit.shape)
        out[fold == k] = scores[fold == k][(slice(None),) + best]
        chosen.append(tuple(int(i) for i in best))
    return out, chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=sorted(MODELS))
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--key', default='student', help="checkpoint key ('student', 'teacher', or 'none')")
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--dataset_dir', default='data/')
    parser.add_argument('--input_size', default=384, type=int)
    parser.add_argument('--output_size', default='480,640', help='model output size H,W')
    parser.add_argument('--work_long', default=320, type=int, help='long side of the working resolution')
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--no_workers', default=4, type=int)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit', default=0, type=int, help='use only the first N images (for tests)')
    parser.add_argument('--seed', default=3407, type=int, help='seeds the sAUC negatives, as in eval_xdata.py')
    parser.add_argument('--cache_dir', default='', help='where the fixation table of each dataset is cached')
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
    table = fixation_table(dataset, args.cache_dir or None)
    stats = FixationStats(table, args.seed)
    n_total = len(dataset) if not args.limit else min(args.limit, len(dataset))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, range(n_total)), batch_size=args.batch_size,
                                         shuffle=False, num_workers=args.no_workers, collate_fn=collate)

    rows, cc_all, ig_all, sauc_all, tic = [], [], [], [], time.time()
    dev, f64 = args.device, torch.float64
    with torch.no_grad():
        for img, sals, _, idxs, _, _ in loader:
            pred = model(img.to(dev)).to(f64)                                             # B x 480 x 640
            for i, idx in enumerate(idxs):
                h, w = working_size(*sals[i].shape, args.work_long)
                s = F.interpolate(pred[i][None, None], size=(h, w), mode='area')[0, 0]
                g = F.interpolate(sals[i].to(dev, f64)[None, None], size=(h, w), mode='area')[0, 0]
                b = torch.from_numpy(stats.center_bias(idx, (h, w))).to(dev, f64)
                yx = table['yx'][idx]
                fix = (torch.from_numpy(np.minimum((yx[:, 0] * h).astype(int), h - 1)).to(dev),
                       torch.from_numpy(np.minimum((yx[:, 1] * w).astype(int), w - 1)).to(dev))
                neg = tuple(torch.from_numpy(a).to(dev) for a in stats.negatives(idx, (h, w)))
                c, ig, sa = grid_scores(s, g, b, fix, neg)
                cc_all.append(c)
                ig_all.append(ig)
                sauc_all.append(sa)
                rows.append({'index': idx, 'image': dataset.ids[idx], 'gt_h': sals[i].shape[0],
                             'gt_w': sals[i].shape[1], 'work_h': h, 'work_w': w, 'n_fix': len(yx),
                             'cc_raw': float(c[RAW]), 'ig_raw': float(ig[RAW]), 'sauc_raw': float(sa[RAW[0]])})

    cc_all, ig_all, sauc_all = np.stack(cc_all), np.stack(ig_all), np.stack(sauc_all)
    fold = np.array([r['index'] % 2 for r in rows])
    cc_cal, cc_pick = cross_fit(cc_all, fold)
    ig_cal, ig_pick = cross_fit(ig_all, fold)
    sauc_cal, sauc_pick = cross_fit(sauc_all, fold)
    for r, a, b_, c in zip(rows, cc_cal, ig_cal, sauc_cal):
        r.update({'cc_cal': float(a), 'ig_cal': float(b_), 'sauc_cal': float(c)})

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'per_image.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(os.path.join(args.out_dir, 'grid.npz'), cc=cc_all.astype(np.float32),
                        ig=ig_all.astype(np.float32), sauc=sauc_all.astype(np.float32),
                        index=np.array([r['index'] for r in rows]), sigmas=SIGMAS, gammas=GAMMAS, weights=WEIGHTS)
    try:
        commit = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short',
                                 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ''

    def named(pick, metric):
        out = []
        for p in pick:
            d = {'sigma': SIGMAS[p[0]]}
            if metric != 'sauc':
                d.update({'gamma': GAMMAS[p[1]], 'w': WEIGHTS[p[2]]})
            d['at_grid_edge'] = (p[0] == len(SIGMAS) - 1 or (metric != 'sauc' and (
                p[1] in (0, len(GAMMAS) - 1) or p[2] == len(WEIGHTS) - 1)))
            out.append(d)
        return out

    summary = {
        'model': args.model, 'ckpt': os.path.abspath(args.ckpt), 'ckpt_sha256': sha256(args.ckpt), 'key': args.key,
        'dataset': args.dataset, 'protocol': 'per-dataset calibration, 2-fold cross-fit (calib_xdata.py)',
        'n_images': len(rows), 'work_long': args.work_long, 'input_size': args.input_size,
        'output_size': list(output_size), 'device': args.device, 'seed': args.seed, 'code_commit': commit,
        'seconds': round(time.time() - tic, 1), 'grid': {'sigmas': SIGMAS, 'gammas': GAMMAS, 'weights': WEIGHTS},
        'chosen': {'cc': named(cc_pick, 'cc'), 'ig': named(ig_pick, 'ig'), 'sauc': named(sauc_pick, 'sauc')},
    }
    for m in ('cc_raw', 'cc_cal', 'ig_raw', 'ig_cal', 'sauc_raw', 'sauc_cal'):
        v = np.array([r[m] for r in rows], dtype=np.float64)
        summary[m] = float(np.nanmean(v))
        summary[m + '_nan'] = int(np.isnan(v).sum())
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({m: round(summary[m], 5) for m in ('cc_raw', 'cc_cal', 'ig_raw', 'ig_cal', 'sauc_raw',
                                                        'sauc_cal')}), f"n={len(rows)}", f"{summary['seconds']}s")


if __name__ == '__main__':
    main()
