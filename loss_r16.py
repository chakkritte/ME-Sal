"""R16 losses (opt-in from vKD.py / vKD-w-semi.py / main.py; defaults of those scripts unchanged).

D(P, Q) = KLD(P, Q) + (1 - CC(P, Q)), computed in float32. cc_safe adds a small epsilon to the standard deviations
(loss.cc divides by the raw std, which gives NaN on a collapsed map).
balanced: L_lab = gt_w * D(P, G) + t_w * D(P, T) + nss_coeff * (1 - sigmoid(NSS(P, F)))  (Semi-PKD fixation term).
"""
import torch

from loss import kldiv, nss

EPS = 1e-6


def cc_safe(s_map, gt):
    b = s_map.size(0)
    s = s_map.reshape(b, -1).float()
    g = gt.reshape(b, -1).float()
    s = (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + EPS)
    g = (g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True) + EPS)
    ab = (s * g).sum(1)
    aa = (s * s).sum(1)
    bb = (g * g).sum(1)
    return torch.mean(ab / torch.sqrt(aa * bb + EPS))


def dist(p, q):
    p, q = p.float(), q.float()
    return kldiv(p, q) + (1 - cc_safe(p, q))


def nss_term(p, fixations):
    return 1 - torch.sigmoid(nss(p.float(), fixations.float()))


def balanced(p, gt, t, fixations, gt_w=1.0, t_w=1.0, nss_coeff=1.0):
    """Returns (total, D(P,G), D(P,T)); total is a 0-dim float32 tensor."""
    d_g = dist(p, gt)
    d_t = dist(p, t.detach())
    total = gt_w * d_g + t_w * d_t
    if nss_coeff > 0:
        total = total + nss_coeff * nss_term(p, fixations)
    return total, d_g, d_t


def read_ids(path):
    with open(path) as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def apply_holdout(data_mod, train_dataset, dataset_dir, input_hw, ids_path):
    """Train on SALICON train minus the hold-out ids; validate on the hold-out ids (train images, clean transform)."""
    hold = read_ids(ids_path)
    hs = set(hold)
    assert hs <= set(train_dataset.img_ids), 'hold-out ids must be SALICON train ids'
    train_dataset.img_ids = [i for i in train_dataset.img_ids if i not in hs]
    val_dataset = data_mod.SaliconDataset(dataset_dir, train=True, input_size_h=input_hw[0], input_size_w=input_hw[1])
    val_dataset.train = False  # train paths, clean val transform
    val_dataset.img_ids = list(hold)
    print('hold-out:', len(val_dataset.img_ids), 'validation images,', len(train_dataset.img_ids), 'training images')
    return train_dataset, val_dataset
