"""R11 part C3: encoder-only / decoder-only CPU latency and torch.profiler table, one model per process.

Same protocol as bench_latency.py (CPU): 384 x 384, batch 1, torch.manual_seed(3407), model.eval(), torch.no_grad(), 6 threads,
10 warm-up passes, 5 trials x 100 timed passes (20 if the warm-up mean exceeds 1000 ms), 2 s pause before each trial,
per-pass perf_counter timing. Encoder = first_conv + blocks + final_expand_layer (the forward of EEEAC2_*), decoder = model.head
fed with the cached encoder outputs (out1..out5). The full model is timed too (consistency check).
Usage (cwd = code dir of the run): python r11_decomp.py --model eeeac2_mlp --mode time|profile --threads 6 --out_json f.json [--out_txt f.txt]
"""
import argparse
import json
import statistics
import sys
import time

import numpy as np
import torch

import models.backbone as backbone
from models.registry import MODELS

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--mode', choices=['time', 'profile'], required=True)
p.add_argument('--threads', type=int, default=6)
p.add_argument('--warmup', type=int, default=10)
p.add_argument('--iters', type=int, default=100)
p.add_argument('--trials', type=int, default=5)
p.add_argument('--slow_ms', type=float, default=1000)
p.add_argument('--slow_iters', type=int, default=20)
p.add_argument('--pause_s', type=float, default=2.0)
p.add_argument('--prof_passes', type=int, default=50)
p.add_argument('--out_json', default='')
p.add_argument('--out_txt', default='')
args = p.parse_args()
torch.set_num_threads(args.threads)
torch.manual_seed(3407)
m = getattr(backbone, MODELS[args.model])(num_channels=3, train_enc=True, load_weight=1, output_size=(480, 640), readout='simple').eval()
x = torch.randn(1, 3, 384, 384)


def encode(x):
    e = m.eeeac2
    x = e.first_conv(x)
    out1 = x
    for i in range(len(e.blocks)):
        x = e.blocks[i](x)
        if i == 3:
            out2 = x
        elif i == 6:
            out3 = x
        elif i == 14:
            out4 = x
    out5 = e.final_expand_layer(x)
    return out1, out2, out3, out4, out5


def time_fn(fn):
    with torch.no_grad():
        wts = []
        for _ in range(args.warmup):
            s = time.perf_counter()
            fn()
            wts.append((time.perf_counter() - s) * 1e3)
        warm = statistics.mean(wts[-5:])
        iters = args.slow_iters if warm > args.slow_ms else args.iters
        allt, tm = [], []
        for _ in range(args.trials):
            time.sleep(args.pause_s)
            ts = []
            for _ in range(iters):
                s = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - s) * 1e3)
            tm.append(statistics.mean(ts))
            allt += ts
    a = np.asarray(allt)
    return {'mean_ms': float(a.mean()), 'std_ms': float(a.std(ddof=1)), 'median_ms': float(np.median(a)),
            'trial_mean_ms_std': statistics.stdev(tm), 'n_timed': int(a.size), 'iters_per_trial': iters}


with torch.no_grad():
    feats = encode(x)
    ref, got = m(x), m.head(*feats)
    assert torch.allclose(ref, got, atol=1e-5), 'encoder + decoder != model'
    print({'model': args.model, 'shapes': [tuple(f.shape) for f in feats], 'threads': torch.get_num_threads()}, flush=True)
if args.mode == 'time':
    out = {'model': args.model, 'threads': torch.get_num_threads(), 'torch': torch.__version__,
           'params_encoder_M': sum(q.numel() for q in m.eeeac2.parameters()) / 1e6,
           'params_decoder_M': sum(q.numel() for q in m.head.parameters()) / 1e6,
           'params_total_M': sum(q.numel() for q in m.parameters()) / 1e6,
           'full': time_fn(lambda: m(x)), 'encoder': time_fn(lambda: encode(x)), 'decoder': time_fn(lambda: m.head(*feats))}
    print(json.dumps(out), flush=True)
    if args.out_json:
        json.dump(out, open(args.out_json, 'w'), indent=1)
else:
    from torch.profiler import ProfilerActivity, profile
    with torch.no_grad():
        for _ in range(args.warmup):
            m(x)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(args.prof_passes):
                m(x)
    tab = prof.key_averages().table(sort_by='self_cpu_time_total', row_limit=15)
    txt = f'model {args.model}, 384x384, batch 1, {torch.get_num_threads()} threads, {args.prof_passes} passes after {args.warmup} warm-up, torch {torch.__version__}\n' + tab
    print(txt)
    if args.out_txt:
        open(args.out_txt, 'w').write(txt + '\n')
