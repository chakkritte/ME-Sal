"""Inference latency and energy of the saliency models (batch 1 by default), with mean, std and percentiles over many runs.

Latency: wall-clock time of one forward pass in eval mode (fixed Gaussian blur included), measured with time.perf_counter;
on CUDA the device is synchronized before and after each pass. Warm-up passes are discarded. The timed passes are split into
--trials trials so that both the per-pass spread and the trial-to-trial spread are reported.

Energy: GPU from the NVML cumulative energy counter (mJ), CPU package from the RAPL powercap counter (uJ, needs read permission
on /sys/class/powercap/intel-rapl:0/energy_uj). Both counters are read around each trial. Idle power is measured for
--idle_s seconds before the model runs, and the dynamic energy per image is (E - P_idle * t) / images.

Other models: --zoo <file.py> names a module with build(name) -> nn.Module and example_inputs(name, h, w, device) -> tuple of
tensors; names not in models/registry.py are built from it and called as model(*example_inputs).

Usage: python bench_latency.py --models eeeac2_mlp eeeac2 --device cuda --out_json results/bench_cuda.json
       python bench_latency.py --models eeeac2_mlp --device cpu --threads 6 --iters 200
       python bench_latency.py --models fastsal --zoo zoo.py --size 480 640 --device cuda
"""
import argparse
import importlib.util
import json
import os
import platform
import statistics
import subprocess
import time

import numpy as np
import torch

import models.backbone as backbone
from models.registry import MODELS

RAPL = '/sys/class/powercap/intel-rapl:0'

parser = argparse.ArgumentParser()
parser.add_argument('--models', nargs='+', required=True, help='short names from models/registry.py')
parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
parser.add_argument('--batch', default=1, type=int)
parser.add_argument('--size', default=[384], type=int, nargs='+',
                    help='input size: one value (square) or height width (training and evaluation use 384)')
parser.add_argument('--zoo', default='', help='python file with build(name) and example_inputs(name, h, w, device)')
parser.add_argument('--output_size', default=[480, 640], type=int, nargs=2, help='output map size (SALICON)')
parser.add_argument('--warmup', default=50, type=int)
parser.add_argument('--iters', default=500, type=int, help='timed passes per trial')
parser.add_argument('--trials', default=5, type=int)
parser.add_argument('--slow_ms', default=0, type=float,
                    help='if the mean of the last 5 warm-up passes exceeds this (ms), use --slow_iters per trial (0 = off)')
parser.add_argument('--slow_iters', default=20, type=int)
parser.add_argument('--threads', default=0, type=int, help='CPU threads for torch (0 = torch default)')
parser.add_argument('--cudnn_benchmark', default=1, type=int)
parser.add_argument('--idle_s', default=10.0, type=float, help='idle power measurement before each model (0 = skip)')
parser.add_argument('--pause_s', default=2.0, type=float, help='pause between trials')
parser.add_argument('--macs', default=1, type=int, help='count MACs with ptflops (CPU, once per model)')
parser.add_argument('--seed', default=3407, type=int)
parser.add_argument('--out_json', default='')
args = parser.parse_args()


class Rapl:
    """CPU package energy in joules from the powercap counter; handles one wrap-around per reading interval."""

    def __init__(self):
        self.ok, self.reason = False, ''
        try:
            self.max_uj = int(open(os.path.join(RAPL, 'max_energy_range_uj')).read())
            int(open(os.path.join(RAPL, 'energy_uj')).read())
            self.ok = True
        except OSError as e:
            self.reason = f'{type(e).__name__}: {e}'

    def read(self):
        return int(open(os.path.join(RAPL, 'energy_uj')).read()) if self.ok else None

    def joules(self, a, b):
        if a is None or b is None:
            return None
        d = b - a
        return (d + self.max_uj if d < 0 else d) / 1e6


class Nvml:
    """GPU energy in joules from nvmlDeviceGetTotalEnergyConsumption (mJ since driver load)."""

    def __init__(self, enabled):
        self.ok, self.reason, self.h = False, '', None
        if not enabled:
            self.reason = 'not a CUDA run'
            return
        try:
            import pynvml
            pynvml.nvmlInit()
            idx = torch.cuda.current_device()
            self.h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            self._f = pynvml.nvmlDeviceGetTotalEnergyConsumption
            self._f(self.h)
            self.name = pynvml.nvmlDeviceGetName(self.h)
            self.driver = pynvml.nvmlSystemGetDriverVersion()
            self.ok = True
        except Exception as e:  # noqa: BLE001 - any NVML failure only disables the GPU energy columns
            self.reason = f'{type(e).__name__}: {e}'

    def read(self):
        return self._f(self.h) if self.ok else None

    @staticmethod
    def joules(a, b):
        return None if a is None or b is None else (b - a) / 1e3


def cpu_name():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=os.path.dirname(os.path.abspath(__file__)),
                                       text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ''


def sync():
    if args.device == 'cuda':
        torch.cuda.synchronize()


def idle_power(rapl, nvml):
    """Mean GPU and CPU package power (W) over args.idle_s seconds with nothing running in this process."""
    if args.idle_s <= 0:
        return None, None
    sync()
    g0, c0, t0 = nvml.read(), rapl.read(), time.perf_counter()
    time.sleep(args.idle_s)
    g1, c1, t1 = nvml.read(), rapl.read(), time.perf_counter()
    eg, ec = nvml.joules(g0, g1), rapl.joules(c0, c1)
    return (None if eg is None else eg / (t1 - t0)), (None if ec is None else ec / (t1 - t0))


def load_zoo(path):
    spec = importlib.util.spec_from_file_location('latency_zoo', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FirstArg(torch.nn.Module):
    """Calls model(x, *extra) so that ptflops, which passes a single tensor, can count models with extra inputs."""

    def __init__(self, model, extra):
        super().__init__()
        self.model, self.extra = model, extra

    def forward(self, x):
        return self.model(x, *self.extra)


def build(name, zoo, h, w, device):
    """Returns the model in eval mode and its batch-args.batch inputs on device."""
    if name in MODELS:
        model = getattr(backbone, MODELS[name])(num_channels=3, train_enc=True, load_weight=1,
                                               output_size=tuple(args.output_size), readout='simple')
        return model.eval(), (torch.randn(args.batch, 3, h, w, device=device),)
    if zoo is None:
        raise SystemExit(f'{name} is not in models/registry.py and no --zoo was given')
    xs = tuple(zoo.example_inputs(name, h, w, device))
    return zoo.build(name).eval(), tuple(x.expand(args.batch, *x.shape[1:]).contiguous() for x in xs)


def bench(name, rapl, nvml, zoo):
    torch.manual_seed(args.seed)
    h, w = (args.size * 2)[:2]
    model, xs = build(name, zoo, h, w, 'cpu')
    n_params = sum(p.numel() for p in model.parameters())
    macs = None
    if args.macs:
        from ptflops import get_model_complexity_info
        with torch.no_grad():
            macs, _ = get_model_complexity_info(FirstArg(model, [x[:1] for x in xs[1:]]), (3, h, w), as_strings=False,
                                                print_per_layer_stat=False, verbose=False)
    model = model.to(args.device)
    xs = tuple(x.to(args.device) for x in xs)

    p_idle_gpu, p_idle_cpu = idle_power(rapl, nvml)
    with torch.no_grad():
        wts = []
        for _ in range(args.warmup):
            sync()
            s = time.perf_counter()
            model(*xs)
            sync()
            wts.append((time.perf_counter() - s) * 1e3)
        warm_ms = statistics.mean(wts[-5:])
        iters = args.slow_iters if args.slow_ms and warm_ms > args.slow_ms else args.iters
        times, trials = [], []
        for _ in range(args.trials):
            time.sleep(args.pause_s)
            ts = []
            g0, c0, t0 = nvml.read(), rapl.read(), time.perf_counter()
            for _ in range(iters):
                sync()
                s = time.perf_counter()
                model(*xs)
                sync()
                ts.append((time.perf_counter() - s) * 1e3)
            g1, c1, t1 = nvml.read(), rapl.read(), time.perf_counter()
            dur, eg, ec = t1 - t0, nvml.joules(g0, g1), rapl.joules(c0, c1)
            n_img = iters * args.batch
            tr = {'mean_ms': statistics.mean(ts), 'std_ms': statistics.stdev(ts), 'duration_s': dur,
                  'gpu_energy_j': eg, 'cpu_energy_j': ec,
                  'gpu_power_w': None if eg is None else eg / dur, 'cpu_power_w': None if ec is None else ec / dur,
                  'gpu_mj_per_image': None if eg is None else eg / n_img * 1e3,
                  'cpu_mj_per_image': None if ec is None else ec / n_img * 1e3,
                  'gpu_dynamic_mj_per_image': None if eg is None or p_idle_gpu is None else (eg - p_idle_gpu * dur) / n_img * 1e3,
                  'cpu_dynamic_mj_per_image': None if ec is None or p_idle_cpu is None else (ec - p_idle_cpu * dur) / n_img * 1e3}
            trials.append(tr)
            times.extend(ts)
    a = np.asarray(times)

    def tmean(k):
        v = [t[k] for t in trials if t[k] is not None]
        return (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else None) if v else (None, None)

    out = {'model': name, 'class': MODELS.get(name, 'zoo'), 'input_hw': [h, w], 'params_m': n_params / 1e6, 'gmacs': None if macs is None else macs / 1e9,
           'latency_ms_mean': float(a.mean()), 'latency_ms_std': float(a.std(ddof=1)),
           'latency_ms_median': float(np.median(a)), 'latency_ms_p5': float(np.percentile(a, 5)),
           'latency_ms_p95': float(np.percentile(a, 95)), 'latency_ms_min': float(a.min()),
           'warmup_last5_mean_ms': warm_ms, 'iters_per_trial': iters,
           'trial_mean_ms_std': statistics.stdev([t['mean_ms'] for t in trials]) if len(trials) > 1 else None,
           'idle_gpu_power_w': p_idle_gpu, 'idle_cpu_power_w': p_idle_cpu, 'n_timed': int(a.size), 'trials': trials}
    for k in ('gpu_power_w', 'cpu_power_w', 'gpu_mj_per_image', 'cpu_mj_per_image', 'gpu_dynamic_mj_per_image',
              'cpu_dynamic_mj_per_image'):
        out[k + '_mean'], out[k + '_std_over_trials'] = tmean(k)
    del model, xs
    if args.device == 'cuda':
        torch.cuda.empty_cache()
    return out


def main():
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
    rapl, nvml = Rapl(), Nvml(args.device == 'cuda')
    zoo = load_zoo(args.zoo) if args.zoo else None
    env = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
           'cudnn_benchmark': bool(args.cudnn_benchmark), 'device': args.device, 'cpu': cpu_name(),
           'cpu_threads_torch': torch.get_num_threads(), 'gpu': nvml.name if nvml.ok else None,
           'driver': nvml.driver if nvml.ok else None, 'nvml_energy': nvml.ok, 'nvml_reason': nvml.reason,
           'rapl_energy': rapl.ok, 'rapl_reason': rapl.reason, 'code_commit': git_commit(),
           'args': vars(args), 'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    print(json.dumps({k: v for k, v in env.items() if k != 'args'}))
    results = []
    for name in args.models:
        r = bench(name, rapl, nvml, zoo)
        results.append(r)
        f = lambda v, fmt: '-' if v is None else fmt % v  # noqa: E731
        print(f"{name}: {r['latency_ms_mean']:.3f} +- {r['latency_ms_std']:.3f} ms (median {r['latency_ms_median']:.3f}, "
              f"p95 {r['latency_ms_p95']:.3f}, trial std {f(r['trial_mean_ms_std'], '%.3f')}), "
              f"GPU {f(r['gpu_power_w_mean'], '%.1f')} W {f(r['gpu_mj_per_image_mean'], '%.1f')} mJ/img, "
              f"CPU {f(r['cpu_power_w_mean'], '%.1f')} W {f(r['cpu_mj_per_image_mean'], '%.1f')} mJ/img, "
              f"{r['params_m']:.3f} M params, {f(r['gmacs'], '%.3f')} GMac", flush=True)
    env['finished'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, 'w') as fh:
            json.dump({'env': env, 'results': results}, fh, indent=1)


if __name__ == '__main__':
    main()
