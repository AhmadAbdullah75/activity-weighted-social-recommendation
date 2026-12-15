"""Yang et al.'s TrustMF truster, trustee, and fused rating predictions."""
import torch
from torch import nn


class TrustMF(nn.Module):
    def __init__(self, users, items, dimension, max_rating=5.):
        super().__init__()
        self.max_rating = max_rating
        # Each independently fitted branch has a truster table, trustee table and item table.
        self.truster = nn.Parameter(torch.empty(2, users, dimension))
        self.trustee = nn.Parameter(torch.empty(2, users, dimension))
        self.items = nn.Parameter(torch.empty(2, items, dimension))
        for param in self.parameters():
            nn.init.uniform_(param, 0., .1)

    def rating_logits(self, users, items):
        return torch.stack(((self.truster[0, users] * self.items[0, items]).sum(dim=-1),
                            (self.trustee[1, users] * self.items[1, items]).sum(dim=-1)))

    def forward(self, users, items):
        return self.max_rating * self.rating_logits(users, items).mean(dim=0).sigmoid()

    def loss(self, users, items, ratings, trusters, trustees, trust_weight, regularization):
        rating_residual = self.rating_logits(users, items).sigmoid() - ratings / self.max_rating
        outgoing = self.truster[:, trusters]
        incoming = self.trustee[:, trustees]
        trust_residual = (outgoing * incoming).sum(dim=-1).sigmoid() - 1.
        penalty = (self.truster[0, users].square().sum() + self.trustee[1, users].square().sum()
                   + self.items[:, items].square().sum() + outgoing.square().sum() + incoming.square().sum())
        return (rating_residual.square().sum() + trust_weight * trust_residual.square().sum()
                + regularization * penalty) / (2 * len(ratings))
