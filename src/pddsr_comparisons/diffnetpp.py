"""Feature-free DiffNet++ with sparse attention on directed Ciao trust links."""
import torch
from torch import nn
from torch.nn import functional as F


def attention_mlp(dimension):
    return nn.Sequential(nn.Linear(2 * dimension, dimension), nn.ReLU(), nn.Linear(dimension, 1, bias=False))


def aggregate(centers, neighbors, edges, attention):
    owners, sources = edges
    messages = neighbors[sources]
    scores = attention(torch.cat((centers[owners], messages), dim=-1)).flatten()
    maxima = scores.new_full((len(centers),), -torch.inf).scatter_reduce_(
        0, owners, scores.detach(), reduce="amax", include_self=True)
    weights = (scores - maxima[owners]).exp()
    totals = scores.new_zeros(len(centers)).index_add_(0, owners, weights)
    return torch.zeros_like(centers).index_add_(0, owners, messages * (weights / totals[owners]).unsqueeze(1))


class DiffusionLayer(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.social = attention_mlp(dimension)
        self.interest = attention_mlp(dimension)
        self.item = attention_mlp(dimension)
        self.mix = attention_mlp(dimension)

    def forward(self, users, items, trust, interactions):
        influence = aggregate(users, users, trust, self.social)
        interest = aggregate(users, items, interactions, self.interest)
        audience = aggregate(items, users, (interactions[1], interactions[0]), self.item)
        channels = torch.stack((influence, interest), dim=1)
        weights = self.mix(torch.cat((users.unsqueeze(1).expand_as(channels), channels), dim=-1)).softmax(dim=1)
        return users + (channels * weights).sum(dim=1), items + audience


class DiffNetPlusPlus(nn.Module):
    def __init__(self, user_count, item_count, pairs, trust, dimension, layers):
        super().__init__()
        self.users = nn.Embedding(user_count, dimension)
        self.items = nn.Embedding(item_count, dimension)
        self.layers = nn.ModuleList(DiffusionLayer(dimension) for _ in range(layers))
        self.register_buffer("interactions", torch.as_tensor(pairs, dtype=torch.long).T.contiguous(), persistent=False)
        self.register_buffer("trust", torch.as_tensor(trust, dtype=torch.long).T.contiguous(), persistent=False)
        for param in self.parameters():
            nn.init.normal_(param, std=.01)

    def propagate(self):
        user_layers, item_layers = [self.users.weight], [self.items.weight]
        for layer in self.layers:
            users, items = layer(user_layers[-1], item_layers[-1], self.trust, self.interactions)
            user_layers.append(users)
            item_layers.append(items)
        return torch.cat(user_layers, dim=-1), torch.cat(item_layers, dim=-1)

    def score(self, users, items, vectors):
        user_vectors, item_vectors = vectors
        return (user_vectors[users] * item_vectors[items]).sum(dim=-1)

    def bpr(self, users, positives, negatives):
        vectors = self.propagate()
        margin = self.score(users, positives, vectors) - self.score(users, negatives, vectors)
        return F.softplus(-margin).mean()
