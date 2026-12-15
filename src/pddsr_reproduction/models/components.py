import math
import numpy as np
import torch
from torch import nn


def behavioral_consistency(a, b, delta):
    """Eq.1 for unambiguous one-rating-per-item diagnostic histories."""
    return 1 + sum(abs(a[i]-b[i]) <= delta for i in a.keys() & b.keys())


def segment_softmax(logits, groups, n):
    maximum = logits.new_full((n,), -torch.inf)
    maximum.scatter_reduce_(0, groups, logits, reduce='amax', include_self=True)
    exponent = torch.exp(logits - maximum[groups])
    total = logits.new_zeros(n).index_add(0, groups, exponent)
    return exponent / total[groups].clamp_min(torch.finfo(logits.dtype).tiny)


class AttentionPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(2*d, d), nn.ReLU(), nn.Linear(d, 1))
        self.project = nn.Linear(d, d)

    def forward(self, values, contexts, groups):
        n = len(contexts)
        aggregate = contexts.new_zeros((n, contexts.shape[1]))
        if len(values):
            scores = self.attention(torch.cat((values, contexts[groups]), dim=-1)).squeeze(-1)
            weight = segment_softmax(scores, groups, n)
            aggregate = aggregate.index_add(0, groups, values * weight[:, None])
        return torch.tanh(self.project(aggregate))


def smooth_confidence(old, current, beta):
    if old.shape != current.shape or not 0 <= beta <= 1:
        raise ValueError('Confidence shape/beta mismatch')
    return (beta * old.detach() + (1-beta) * current.detach()).detach()


def should_refresh(epoch, interval=5):
    return epoch > 0 and epoch % interval == 0


def denoise(edges, confidence, n_users, epsilon=5, gamma=.5, H=.02,
            rounding='floor', log_operator='identity', candidate_mask=None):
    """Eq.15; original outgoing degrees ALWAYS, original edges by default."""
    edges, confidence = np.asarray(edges), np.asarray(confidence)
    if len(edges) != len(confidence) or not np.isfinite(confidence).all():
        raise ValueError('Confidence must match original edges')
    degree = np.bincount(edges[:, 0], minlength=n_users)
    log = np.log10(np.maximum(degree, 1))
    operators = dict(identity=lambda x: x, floor=np.floor, ceil=np.ceil)
    if log_operator not in operators:
        raise ValueError(log_operator)
    ratio = np.where(degree < epsilon, 0, operators[log_operator](log) ** gamma * H)
    if ((ratio < 0) | (ratio > 1) | ~np.isfinite(ratio)).any():
        raise ValueError('Eq.15 ratio outside [0,1]; no silent clipping')
    rounds = dict(floor=np.floor, ceil=np.ceil, nearest=np.rint)
    if rounding not in rounds:
        raise ValueError(rounding)
    removals = rounds[rounding](ratio * degree).astype(int)
    retained = np.zeros(len(edges), dtype=bool)
    candidates = np.arange(len(edges)) if candidate_mask is None else np.flatnonzero(candidate_mask)
    # Lexsort: user, descending confidence, ascending friend ID.
    order = candidates[np.lexsort((edges[candidates, 1], -confidence[candidates], edges[candidates, 0]))]
    starts = np.r_[0, np.flatnonzero(np.diff(edges[order, 0]))+1, len(order)] if len(order) else [0]
    for a, b in zip(starts[:-1], starts[1:]):
        ix = order[a:b]
        u = edges[ix[0], 0]
        keep = max(0, len(ix)-removals[u])
        retained[ix[:keep]] = True
    return retained, ratio


def initialize_uniform(module):
    """Explicit uniform interpretation of the paper's underspecified defaults."""
    for name, parameter in module.named_parameters():
        if parameter.ndim >= 2:
            bound = 1/math.sqrt(parameter.shape[-1])
        else:
            bound = 1/math.sqrt(max(parameter.numel(), 1))
        nn.init.uniform_(parameter, -bound, bound)
    for child in module.modules():
        if isinstance(child, nn.LayerNorm):
            nn.init.ones_(child.weight)
            nn.init.zeros_(child.bias)
