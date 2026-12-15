"""Minimal pair-aware readout, isolated from every previously measured version.

q(u,v) = linear([h_u,h_v]) + h_u^T W h_v / sqrt(d).
W starts at zero. Encoders, histories, score predictor and losses are unchanged.
This adds expressivity; it neither recovers the author architecture nor proves
that ranking quality will improve.
"""
import copy
import math
import numpy as np
import torch
from torch import nn

from pddsr_reproduction.models.confidence import HistoryConfidence
from pddsr_reproduction.models.pddsr import PDDSR

ARMS = ('additive_reference', 'pair_base', 'pair_activity')


class PairwiseHistoryConfidence(HistoryConfidence):
    @classmethod
    def from_existing(cls, original):
        """Copy an initialized encoder without drawing RNG or changing its values."""
        if original.readout.in_features % 2:
            raise ValueError('Expected two equal-sized history vectors')
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.config = dict(original.config)
        model.encoder = copy.deepcopy(original.encoder)
        model.readout = copy.deepcopy(original.readout)
        d = original.readout.in_features // 2
        model.pair_weight = nn.Parameter(original.readout.weight.new_zeros((d, d)))
        model.train(original.training)
        return model

    def __init__(self, d, config):
        super().__init__(d, config)
        self.pair_weight = nn.Parameter(self.readout.weight.new_zeros((d, d)))

    def score_encoded(self, encoded_pairs):
        d = self.pair_weight.shape[0]
        if encoded_pairs.ndim != 3 or tuple(encoded_pairs.shape[1:]) != (2, d):
            raise ValueError('Expected N by 2 by d encoded pairs')
        u, v = encoded_pairs.unbind(1)
        additive = self.readout(encoded_pairs.reshape(len(u), 2*d)).squeeze(-1)
        interaction = ((u @ self.pair_weight) * v).sum(-1) / math.sqrt(d)
        return additive + interaction

    def forward(self, pairs, graph, item_embedding):
        pairs = np.asarray(pairs)
        if (pairs.ndim != 2 or pairs.shape[1] != 2 or not np.isfinite(pairs).all() or
                not np.equal(pairs, pairs.astype(np.int64)).all() or
                (pairs < 0).any() or (pairs >= len(graph.histories)).any()):
            raise ValueError('Invalid user pairs')
        if not len(pairs):
            return self.readout.weight.new_empty(0)
        unique, inverse = np.unique(pairs.astype(np.int64), return_inverse=True)
        encoded = self.encode_histories(unique, graph, item_embedding)
        paired = encoded[torch.as_tensor(inverse, device=encoded.device)].reshape(len(pairs), 2, -1)
        return self.score_encoded(paired)


class PairwisePDDSR(PDDSR):
    def __init__(self, data, config):
        super().__init__(data, copy.deepcopy(config))
        self.confidence = PairwiseHistoryConfidence.from_existing(self.confidence)


def make_model(arm, data, config):
    if arm not in ARMS:
        raise ValueError('Unknown comparison arm')
    return PDDSR(data, copy.deepcopy(config)) if arm == 'additive_reference' else PairwisePDDSR(data, config)


def retention_arguments(arm):
    if arm not in ARMS:
        raise ValueError('Unknown comparison arm')
    # Compare activity modulation against the SAME pair-aware base. The old
    # floor2 is deliberately excluded because it is nonbinding at these settings.
    return dict(variant='activity_only', strength=.25, floor=0) if arm == 'pair_activity' else dict(variant='base', strength=1., floor=0)
