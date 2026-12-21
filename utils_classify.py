import torch

import utils as _base
from utils import *


HYPER_THRESHOLD_CLASSIFY = 0.5


def classification_metric_gpu(y_true, logits):
    y = y_true.detach().float().reshape(-1)
    s = logits.detach().float().reshape(-1)
    nan = torch.tensor(float('nan'), device=s.device)
    if y.numel() == 0 or y.min() == y.max():
        return nan, nan, nan

    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())


    pred = (s > 0).float()
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    denom = 2.0 * tp + fp + fn
    f1 = nan if denom == 0 else torch.tensor(2.0 * tp / denom, device=s.device)


    order = torch.argsort(s, descending=True)
    ys = y[order]
    tp_c = torch.cumsum(ys, dim=0)
    fp_c = torch.cumsum(1.0 - ys, dim=0)
    prec_c = tp_c / (tp_c + fp_c).clamp_min(1e-12)
    aupr = (prec_c * ys).sum() / max(n1, 1.0)


    rank = torch.argsort(torch.argsort(s)).float() + 1.0
    auc = (rank[y == 1].sum() - n1 * (n1 + 1) / 2.0) / max(n1 * n0, 1.0)
    return aupr, auc, f1


HYPER_POSITIVE_WEIGHT = 100.0


def construct_hyper_classify(train_indices, train_labels):
    label = train_labels.float()
    positive = (label > HYPER_THRESHOLD_CLASSIFY)
    scaled = torch.where(positive,
                         torch.full_like(label, HYPER_POSITIVE_WEIGHT),
                         torch.zeros_like(label))
    return _base.construct_hyper(train_indices, scaled)
