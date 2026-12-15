"""Biased matrix factorization using explicit training ratings."""
import torch
from torch import nn


class RatingMF(nn.Module):
    def __init__(self, data, arrays, dimension):
        super().__init__()
        self.register_buffer("mean", torch.tensor(data["ratings"][arrays["train"]].mean(), dtype=torch.float32))
        self.users = nn.Embedding(len(data["user_ids"]), dimension)
        self.items = nn.Embedding(len(data["item_ids"]), dimension)
        self.user_bias = nn.Embedding(len(data["user_ids"]), 1)
        self.item_bias = nn.Embedding(len(data["item_ids"]), 1)
        with torch.no_grad():
            for table, counts in ((self.users, arrays["user_activity"]), (self.items, arrays["item_count"])):
                nn.init.normal_(table.weight, std=.05)
                table.weight[torch.as_tensor(counts == 0)] = 0
            nn.init.zeros_(self.user_bias.weight)
            nn.init.zeros_(self.item_bias.weight)

    def forward(self, users, items):
        dot = (self.users(users) * self.items(items)).sum(dim=-1)
        return self.mean + self.user_bias(users).squeeze(-1) + self.item_bias(items).squeeze(-1) + dot
