"""Interaction-anchored, personalized social residual: a research candidate.

Backbone: He et al., LightGCN, https://arxiv.org/abs/2002.02126.
Motivation: Quan et al., https://arxiv.org/abs/2303.08346, and Jiang et al.,
https://arxiv.org/abs/2401.14606. This composition is not claimed novel or better.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pddsr_comparisons.lightgcn import LightGCN


class ActivityGatedSocialResidual(LightGCN):
    """Retain the interaction path; use social information as a bounded residual.

    q_uv = relu(cos(z_u,z_v)) sqrt(a_u a_v / ((a_u+5)(a_v+5)))
    m_u = sum_v q_uv z_v / sum_v q_uv
    g_u = cap sigmoid(theta) tau/(tau+a_u) mean_v(q_uv)
    z'_u = z_u + g_u (m_u-z_u), with an exact z_u fallback if sum q=0.

    z are LightGCN embeddings. a and tau use training counts only. Item vectors
    are unchanged. A zero cap exactly recovers the backbone, including its BPR
    and sampled-embedding L2 loss. There is no social-link BCE or rating offset.
    """

    def __init__(self, users, items, pairs, edges, activity, dimension=8, layers=3,
                 gate_cap=.25, tau=5., confidence_mode="personalized"):
        edges, activity = np.asarray(edges), np.asarray(activity)
        if (not math.isfinite(gate_cap) or not 0 <= gate_cap <= 1 or
                not math.isfinite(tau) or tau <= 0 or confidence_mode not in ("personalized", "uniform")):
            raise ValueError("Invalid gate configuration")
        if (edges.ndim != 2 or edges.shape[1] != 2 or not np.isfinite(edges).all() or
                not np.equal(edges, edges.astype(np.int64)).all() or
                (edges < 0).any() or (edges >= users).any()):
            raise ValueError("Invalid directed social edges")
        if activity.shape != (users,) or not np.isfinite(activity).all() or (activity < 0).any():
            raise ValueError("Invalid training activity")
        if users < 1 or items < 1 or dimension < 1 or layers < 0:
            raise ValueError("Invalid backbone configuration")
        super().__init__(users, items, pairs, dimension, layers)
        self.gate_cap, self.confidence_mode = float(gate_cap), confidence_mode
        self.gate_logit = nn.Parameter(torch.tensor(0.), requires_grad=gate_cap > 0)
        self.register_buffer("social_source", torch.as_tensor(edges[:, 0], dtype=torch.long), persistent=False)
        self.register_buffer("social_target", torch.as_tensor(edges[:, 1], dtype=torch.long), persistent=False)
        self.register_buffer("activity", torch.as_tensor(activity, dtype=torch.float32), persistent=False)
        self.register_buffer("tau", torch.tensor(float(tau)))

    def social_components(self, vectors):
        z = vectors[:self.users]
        source, target = self.social_source, self.social_target
        a = self.activity / (self.activity + 5.)
        support = torch.sqrt(a[source] * a[target])
        if self.confidence_mode == "personalized":
            normalized = F.normalize(z, dim=-1, eps=1e-12)
            affinity = (normalized[source] * normalized[target]).sum(-1).clamp(0, 1)
            weight = affinity * support
        else:
            weight = ((self.activity[source] > 0) & (self.activity[target] > 0)).to(z.dtype)
        total = z.new_zeros(self.users).index_add(0, source, weight)
        degree = torch.bincount(source, minlength=self.users).to(z.dtype)
        message = z.new_zeros(z.shape).index_add(0, source, weight[:, None] * z[target])
        message = message / total.clamp_min(1e-12)[:, None]
        valid = total > 0
        message = torch.where(valid[:, None], message, z)
        reliability = (total / degree.clamp_min(1)).clamp(0, 1)
        activity_gate = self.tau / (self.tau + self.activity)
        gate = self.gate_cap * torch.sigmoid(self.gate_logit) * activity_gate * reliability
        gate = torch.where(valid, gate, torch.zeros_like(gate))
        return weight, message, gate

    def propagate(self):
        vectors = super().propagate()
        if self.gate_cap == 0:
            return vectors
        _, message, gate = self.social_components(vectors)
        users = vectors[:self.users]
        revised = users + gate[:, None] * (message - users)
        return torch.cat((revised, vectors[self.users:]), dim=0)
