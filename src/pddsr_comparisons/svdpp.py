"""Koren's SVD++ rating model, equation (15), with training-only histories."""
import numpy as np
import torch
from torch import nn


class SVDPlusPlus(nn.Module):
    def __init__(self, data, arrays, dimension):
        super().__init__()
        users, items = len(data["user_ids"]), len(data["item_ids"])
        train = arrays["train"]
        pairs = data["pairs"][train]
        counts = arrays["user_activity"]
        self.register_buffer("mean", torch.tensor(data["ratings"][train].mean(), dtype=torch.float32))
        self.register_buffer("history_items", torch.tensor(pairs[:, 1], dtype=torch.long), persistent=False)
        self.register_buffer("history_offsets", torch.tensor(np.r_[0, counts.cumsum()]), persistent=False)
        self.user_factors = nn.Embedding(users, dimension)
        self.item_factors = nn.Embedding(items, dimension)
        self.implicit_factors = nn.EmbeddingBag(items, dimension, mode="sum", include_last_offset=True)
        self.user_bias = nn.Embedding(users, 1)
        self.item_bias = nn.Embedding(items, 1)
        with torch.no_grad():
            for layer in (self.user_factors, self.item_factors, self.implicit_factors):
                nn.init.normal_(layer.weight, std=0.05)
            for layer in (self.user_bias, self.item_bias):
                nn.init.zeros_(layer.weight)
            self.user_factors.weight[torch.from_numpy(counts == 0)] = 0
            self.item_factors.weight[torch.from_numpy(arrays["item_count"] == 0)] = 0

    def user_vectors(self, users):
        starts = self.history_offsets[users]
        counts = self.history_offsets[users + 1] - starts
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        indices = torch.arange(offsets[-1], device=users.device)
        indices += torch.repeat_interleave(starts - offsets[:-1], counts, output_size=indices.numel())
        implicit = self.implicit_factors(self.history_items[indices], offsets)
        return self.user_factors(users) + implicit * counts.clamp_min(1).rsqrt().unsqueeze(1)

    def score(self, users, items, user_vectors):
        return (self.mean + self.user_bias(users).flatten() + self.item_bias(items).flatten()
                + (user_vectors * self.item_factors(items)).sum(dim=-1))

    def forward(self, users, items):
        unique, inverse = torch.unique(users, sorted=True, return_inverse=True)
        return self.score(users, items, self.user_vectors(unique)[inverse])
