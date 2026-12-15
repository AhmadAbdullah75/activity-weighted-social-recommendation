"""Neural matrix factorization with separate GMF and MLP embeddings."""
import torch
from torch import nn


class NeuMF(nn.Module):
    def __init__(self, users, items, dimension):
        super().__init__()
        self.gmf_user = nn.Embedding(users, dimension)
        self.gmf_item = nn.Embedding(items, dimension)
        self.mlp_user = nn.Embedding(users, 2 * dimension)
        self.mlp_item = nn.Embedding(items, 2 * dimension)
        self.mlp = nn.Sequential(
            nn.Linear(4 * dimension, 4 * dimension), nn.ReLU(),
            nn.Linear(4 * dimension, 2 * dimension), nn.ReLU(),
            nn.Linear(2 * dimension, dimension), nn.ReLU(),
        )
        self.output = nn.Linear(2 * dimension, 1)
        for embedding in (self.gmf_user, self.gmf_item, self.mlp_user, self.mlp_item):
            nn.init.normal_(embedding.weight, std=.01)

    def forward(self, users, items):
        gmf = self.gmf_user(users) * self.gmf_item(items)
        mlp = self.mlp(torch.cat((self.mlp_user(users), self.mlp_item(items)), dim=-1))
        return self.output(torch.cat((gmf, mlp), dim=-1)).squeeze(-1)
