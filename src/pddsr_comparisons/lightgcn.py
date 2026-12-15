"""LightGCN on the symmetric, degree-normalized training interaction graph."""
import torch
from torch import nn
from torch.nn import functional as F


class LightGCN(nn.Module):
    def __init__(self, users, items, pairs, dimension, layers):
        super().__init__()
        self.users = users
        self.layers = layers
        owners, item_nodes = torch.as_tensor(pairs, dtype=torch.long).unbind(1)
        item_nodes = item_nodes + users
        source = torch.cat((owners, item_nodes))
        target = torch.cat((item_nodes, owners))
        nodes = users + items
        inverse_root = torch.bincount(source, minlength=nodes).clamp_min(1).float().rsqrt()
        graph = torch.sparse_coo_tensor(torch.stack((source, target)),
                                        inverse_root[source] * inverse_root[target], (nodes, nodes)).coalesce()
        self.register_buffer("graph", graph, persistent=False)
        self.embedding = nn.Embedding(nodes, dimension)
        nn.init.xavier_uniform_(self.embedding.weight)

    def propagate(self):
        layer = total = self.embedding.weight
        for _ in range(self.layers):
            layer = torch.sparse.mm(self.graph, layer)
            total = total + layer
        return total / (self.layers + 1)

    def score(self, users, items, vectors):
        return (vectors[users] * vectors[items + self.users]).sum(dim=-1)

    def bpr(self, users, positives, negatives, regularization):
        vectors = self.propagate()
        margin = self.score(users, positives, vectors) - self.score(users, negatives, vectors)
        initial = self.embedding(torch.stack((users, positives + self.users, negatives + self.users)))
        return F.softplus(-margin).mean() + regularization * initial.square().sum() / (2 * len(users))
