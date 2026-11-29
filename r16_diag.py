"""R16 instability diagnosis helpers for vKD-w-semi.py (opt-in --diag / --bench_steps; no effect otherwise)."""
import copy, math, sys, time
import torch


class PhaseDone(Exception):
    pass


def grad_norm(model):
    gs = [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
    return float(torch.norm(torch.stack(gs))) if gs else 0.0


def _stats(t):
    t = t.detach().float()
    fin = torch.isfinite(t)
    nf = int((~fin).sum())
    tf = t[fin] if nf else t
    b = t.view(t.size(0), -1)
    sd = b.std(1).min().item() if not nf else float('nan')
    return nf, (tf.min().item() if tf.numel() else float('nan')), (tf.max().item() if tf.numel() else float('nan')), sd


def _bn(model):
    rv, rm, nf = 0.0, 0.0, 0
    for n, b in model.named_buffers():
        if b.dtype.is_floating_point:
            nf += int((~torch.isfinite(b)).sum())
            if n.endswith('running_var'):
                rv = max(rv, float(b.abs().max()))
            elif n.endswith('running_mean'):
                rm = max(rm, float(b.abs().max()))
    pm = max(float(p.detach().abs().max()) for p in model.parameters())
    pnf = sum(int((~torch.isfinite(p)).sum()) for p in model.parameters())
    return rv, rm, nf, pm, pnf


class Diag:
    def __init__(self, args):
        self.a = args
        self.n = max(args.diag, 1)
        self.k = {'lab': 0, 'unl': 0}
        self.ema = {}
        self.snap = None
        self.dumped = False
        self.bench = {}

    def _snapshot(self, model, opt, scaler):
        self.snap = {'student': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                     'optimizer': copy.deepcopy(opt.state_dict()), 'scaler': scaler.state_dict(), 'where': self.where}

    def step(self, ph, epoch, idx, loss, gn, scaler, model, opt, img, out, tgt):
        self.k[ph] += 1
        k = self.k[ph]
        self.where = (ph, epoch, idx)
        if self.a.bench_steps > 0:
            return self._bench(ph, k)
        lv = float(loss.detach())
        e = self.ema.get(ph)
        skip = gn is not None and not math.isfinite(gn)  # fp16 GradScaler overflow: step skipped (normal while the scale probes)
        anom = not math.isfinite(lv)
        if e is not None and k > 50 and math.isfinite(lv) and lv > 3 * e:
            anom = True
        onf, omin, omax, osd = _stats(out)
        tnf, tmin, tmax, tsd = _stats(tgt)
        rv, rm, bnf, pm, pnf = _bn(model)
        anom = anom or onf > 0 or tnf > 0 or bnf > 0 or pnf > 0
        if math.isfinite(lv):
            self.ema[ph] = lv if e is None else 0.98 * e + 0.02 * lv
        if k % self.n == 0 or anom or skip:
            print('DIAG%s %s e%d i%d loss %.5f ema %.5f gn %s scale %.0f lr %.2e | out nf %d min %.3g max %.3g minsd %.3g | '
                  'tgt nf %d max %.3g | bn rv %.3g rm %.3g nf %d | par max %.3g nf %d' % (
                      '-ANOM' if anom else ('-SKIP' if skip else ''), ph, epoch, idx, lv, self.ema.get(ph, float('nan')),
                      'None' if gn is None else '%.4g' % gn, scaler.get_scale() if scaler.is_enabled() else 1,
                      opt.param_groups[0]['lr'], onf, omin, omax, osd, tnf, tmax, rv, rm, bnf, pm, pnf))
            sys.stdout.flush()
        if anom and not self.dumped and self.snap is not None:
            torch.save({'before': self.snap, 'at': self.where, 'loss': lv, 'gn': gn,
                        'img': img.detach().cpu(), 'tgt': tgt.detach().float().cpu()}, self.a.model_val_path + '.diag_dump.pt')
            print('DIAG dump saved (snapshot from %s, anomaly at %s)' % (self.snap['where'], self.where))
            self.dumped = True
        if k % self.n == 0 and not anom and not skip:
            self._snapshot(model, opt, scaler)

    def _bench(self, ph, k):
        if k == 5:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); self.bench[ph] = time.time()
        elif k == 5 + self.a.bench_steps:
            torch.cuda.synchronize()
            dt = (time.time() - self.bench[ph]) / self.a.bench_steps
            print('BENCH amp %s phase %s sec/step %.4f peak_mem_GB %.2f' % (
                self.a.amp, ph, dt, torch.cuda.max_memory_allocated() / 2**30))
            sys.stdout.flush()
            raise PhaseDone
