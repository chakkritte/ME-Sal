"""Saliency-guided cropping scored against human fixations (zero-shot, native ground-truth resolution).

For each image, one window with the aspect ratio of the image and side scale s (window = round(s*H) x round(s*W),
area about s^2) is placed where the sum of the map is largest. The search is exhaustive with stride 1, using an integral
image; ties (relative 1e-12) go to the window whose center is closest to the image center, then to the first in raster
order. The window is scored by its fixation coverage: fixation pixels inside the window / fixation pixels in the image.

Maps:
  --arm model   prediction of a checkpoint, with the eval_xdata.py protocol (input_size x input_size, ImageNet
                normalization, output 480 x 640 with the model's fixed blur, bilinear resize to the GT size)
  --arm center  window centered in the image (no map)
  --arm oracle  ground-truth saliency map of the same image (upper reference: built from the fixations it is scored on)
  --arm zoo     published model with its own code, weights and preprocessing (zoo_models.py; --zoo, --ckpt): its
                official output map (480 x 640) resized bilinearly to the GT size; search and scoring as for --arm model
Datasets, loaders and the fixation definition are those of eval_xdata.py.

Example:
    python crop_eval.py --arm model --model eeeac2_mlp --ckpt ckpt.pt --dataset mit1003 --out_dir eval/crop_mit
    python crop_eval.py --arm center --dataset mit1003 --out_dir eval/crop_mit_center
Writes <out_dir>/summary.json and <out_dir>/per_image.csv. --check verifies the search on the first images by direct sums.
"""
import argparse
import csv
import json
import os
import random
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F

import models.backbone as backbone
from eval_xdata import DATASETS, NativeFixationDataset, collate, sha256
from models.registry import MODELS

SCALES = (0.5, 0.7)


def window_size(h, w, s):
    return max(1, int(round(s * h))), max(1, int(round(s * w)))


def window_sums(m, wh, ww):
    """Sum of m over every wh x ww window (stride 1), as an (H - wh + 1) x (W - ww + 1) array."""
    ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(m, axis=0, dtype=np.float64), axis=1)
    return ii[wh:, ww:] - ii[:-wh, ww:] - ii[wh:, :-ww] + ii[:-wh, :-ww]


def best_window(m, wh, ww):
    """Top-left (y, x) of the window with the largest sum of m, ties to the most central, then raster order."""
    s = window_sums(m, wh, ww)
    top = s.max()
    ys, xs = np.nonzero(s >= top - 1e-12 * max(abs(top), 1e-300))
    if len(ys) == 1:
        return int(ys[0]), int(xs[0])
    h, w = m.shape
    d = (ys + wh / 2 - h / 2) ** 2 + (xs + ww / 2 - w / 2) ** 2
    k = np.flatnonzero(d == d.min())[0]  # np.nonzero is in raster order
    return int(ys[k]), int(xs[k])


def center_window(h, w, wh, ww):
    return (h - wh) // 2, (w - ww) // 2


def coverage(fix, y, x, wh, ww):
    n = fix.sum()
    return float(fix[y:y + wh, x:x + ww].sum() / n) if n else float('nan')


def check_search(m, wh, ww, y, x, rng, n=500):
    """Direct sums: the chosen window equals the integral-image value and no sampled window exceeds it."""
    direct = m[y:y + wh, x:x + ww].sum(dtype=np.float64)
    assert np.isclose(direct, window_sums(m, wh, ww)[y, x], rtol=1e-9), 'integral image mismatch'
    for _ in range(n):
        yy, xx = rng.integers(0, m.shape[0] - wh + 1), rng.integers(0, m.shape[1] - ww + 1)
        assert m[yy:yy + wh, xx:xx + ww].sum(dtype=np.float64) <= direct * (1 + 1e-9) + 1e-12, 'better window found'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', required=True, choices=('model', 'center', 'oracle', 'zoo'))
    parser.add_argument('--zoo', choices=('fastsal_a', 'semipkd'), help='--arm zoo: published model')
    parser.add_argument('--zoo_dir', default='/mnt/nvme1/proj/2026/ME-Sal/paper/runs/latency/zoo')
    parser.add_argument('--model', choices=sorted(MODELS))
    parser.add_argument('--ckpt', default='')
    parser.add_argument('--key', default='student', help="checkpoint key ('student', 'teacher', or 'none')")
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--dataset_dir', default='data/')
    parser.add_argument('--input_size', default=384, type=int)
    parser.add_argument('--output_size', default='480,640')
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--no_workers', default=4, type=int)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit', default=0, type=int)
    parser.add_argument('--check', default=0, type=int, help='verify the search by direct sums on the first N images')
    parser.add_argument('--seed', default=3407, type=int)
    parser.add_argument('--out_dir', required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(args.seed)

    model = None
    if args.arm == 'model':
        assert args.model and args.ckpt, '--arm model needs --model and --ckpt'
        output_size = tuple(int(v) for v in args.output_size.split(','))
        model = getattr(backbone, MODELS[args.model])(num_channels=3, train_enc=True, load_weight=1,
                                                      output_size=output_size, readout='simple')
        state = torch.load(args.ckpt, map_location='cpu')
        if args.key != 'none':
            state = state[args.key]
        model.load_state_dict(state, strict=True)
        model = model.to(args.device).eval()

    adapter = None
    if args.arm == 'zoo':
        from zoo_models import ZooAdapter
        assert args.zoo and args.ckpt, '--arm zoo needs --zoo and --ckpt'
        adapter = ZooAdapter(args.zoo, args.ckpt, args.device, args.zoo_dir)

    dataset = NativeFixationDataset(args.dataset_dir, args.dataset, input_size=args.input_size)
    if adapter is not None:
        dataset.transform = adapter.transform  # the model's own preprocessing (PIL image -> tensor)
    n_total = len(dataset) if not args.limit else min(args.limit, len(dataset))
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, range(n_total)), batch_size=args.batch_size,
                                         shuffle=False, num_workers=args.no_workers, collate_fn=collate)

    rows, tic, n_checked = [], time.time(), 0
    with torch.no_grad():
        for img, sals, fixs, idxs, hs, ws in loader:
            pred = model(img.to(args.device)).float().cpu() if model is not None else None
            if adapter is not None:
                pred = adapter.predict(img)
            for i, idx in enumerate(idxs):
                g, fix = sals[i].numpy(), fixs[i].numpy() > 0
                h, w = g.shape
                if args.arm in ('model', 'zoo'):
                    m = F.interpolate(pred[i:i + 1].unsqueeze(1), size=(h, w), mode='bilinear',
                                      align_corners=False)[0, 0].numpy().astype(np.float64)
                elif args.arm == 'oracle':
                    m = g.astype(np.float64)
                row = {'index': idx, 'image': dataset.ids[idx], 'h': h, 'w': w, 'n_fix': int(fix.sum())}
                for s in SCALES:
                    wh, ww = window_size(h, w, s)
                    t0 = time.perf_counter()
                    y, x = center_window(h, w, wh, ww) if args.arm == 'center' else best_window(m, wh, ww)
                    row[f'search_ms_s{s}'] = 1000 * (time.perf_counter() - t0)
                    if args.arm != 'center' and n_checked < args.check:
                        check_search(m, wh, ww, y, x, rng)
                    row[f'y_s{s}'], row[f'x_s{s}'], row[f'cov_s{s}'] = y, x, coverage(fix, y, x, wh, ww)
                n_checked += 1
                rows.append(row)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'per_image.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    try:
        commit = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', '--short',
                                 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ''
    summary = {'arm': args.arm, 'model': args.model, 'key': args.key, 'dataset': args.dataset,
               'ckpt': os.path.abspath(args.ckpt) if args.ckpt else '',
               'ckpt_sha256': sha256(args.ckpt) if args.ckpt else '', 'protocol': 'crop_eval.py (eval_xdata.py maps)',
               'n_images': len(rows), 'n_no_fix': sum(r['n_fix'] == 0 for r in rows), 'checked': min(n_checked, args.check),
               'scales': list(SCALES), 'device': args.device, 'seed': args.seed, 'code_commit': commit,
               'seconds': round(time.time() - tic, 1)}
    if args.arm == 'zoo':
        summary['zoo'] = args.zoo
    for s in SCALES:
        v = np.array([r[f'cov_s{s}'] for r in rows], dtype=np.float64)
        summary[f'cov_s{s}'] = float(np.nanmean(v))
        summary[f'cov_s{s}_std'] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
        summary[f'search_ms_s{s}'] = float(np.mean([r[f'search_ms_s{s}'] for r in rows]))
    with open(os.path.join(args.out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: round(summary[k], 4) for k in summary if k.startswith(('cov_', 'search_'))}),
          f"n={len(rows)}", f"{summary['seconds']}s")


if __name__ == '__main__':
    main()
