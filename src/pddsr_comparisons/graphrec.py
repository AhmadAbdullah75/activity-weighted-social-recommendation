"""GraphRec with complete, directed Ciao neighborhoods and opinion attention."""
import torch
from torch import nn


class Neighborhood(nn.Module):
    def __init__(self, owners, neighbors, size, opinions=None):
        super().__init__()
        owners, neighbors = torch.as_tensor(owners).long(), torch.as_tensor(neighbors).long()
        order = torch.argsort(owners, stable=True)
        offsets = torch.cat((owners.new_zeros(1), torch.bincount(owners, minlength=size).cumsum(0)))
        self.register_buffer("offsets", offsets, persistent=False)
        self.register_buffer("neighbors", neighbors[order], persistent=False)
        if opinions is not None:
            self.register_buffer("opinions", torch.as_tensor(opinions, dtype=torch.float32)[order], persistent=False)

    def edges(self, nodes):
        starts = self.offsets[nodes]
        counts = self.offsets[nodes + 1] - starts
        stops = counts.cumsum(0)
        relative = torch.arange(stops[-1], device=nodes.device)
        owners = torch.arange(len(nodes), device=nodes.device).repeat_interleave(counts, output_size=len(relative))
        rows = relative + (starts + counts - stops)[owners]
        return owners, self.neighbors[rows], rows


class Attention(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        # A shared scalar bias cancels in the per-owner softmax.
        self.logits = nn.Sequential(nn.Linear(2 * dimension, dimension), nn.ReLU(), nn.Linear(dimension, 1, bias=False))
        self.project = nn.Linear(dimension, dimension)

    def forward(self, focus, owners, messages):
        scores = self.logits(torch.cat((messages, focus[owners]), dim=1)).flatten()
        maxima = scores.new_full((len(focus),), -torch.inf).scatter_reduce_(
            0, owners, scores.detach(), reduce="amax", include_self=True)
        weights = (scores - maxima[owners]).exp()
        totals = scores.new_zeros(len(focus)).index_add_(0, owners, weights)
        weighted = messages * (weights / totals[owners]).unsqueeze(1)
        pooled = torch.zeros_like(focus).index_add_(0, owners, weighted)
        return self.project(pooled).relu()


class GraphRec(nn.Module):
    def __init__(self, users, items, pairs, ratings, edges, dimension, dropout):
        super().__init__()
        self.user_items = Neighborhood(pairs[:, 0], pairs[:, 1], users, ratings)
        self.item_users = Neighborhood(pairs[:, 1], pairs[:, 0], items, ratings)
        self.social = Neighborhood(edges[:, 0], edges[:, 1], users)
        self.users = nn.Embedding(users, dimension)
        self.items = nn.Embedding(items, dimension)
        self.opinions = nn.Embedding(5, dimension)
        self.user_messages = nn.Sequential(nn.Linear(2 * dimension, dimension), nn.ReLU(), nn.Linear(dimension, dimension))
        self.item_messages = nn.Sequential(nn.Linear(2 * dimension, dimension), nn.ReLU(), nn.Linear(dimension, dimension))
        self.user_attention = Attention(dimension)
        self.item_attention = Attention(dimension)
        self.social_attention = Attention(dimension)
        self.user_fusion = nn.Sequential(nn.Linear(2 * dimension, dimension), nn.ReLU(), nn.Dropout(dropout),
                                         nn.Linear(dimension, dimension), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(2 * dimension, dimension), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(dimension, dimension), nn.ReLU(), nn.Linear(dimension, 1))

    def opinion(self, ratings):
        values = ratings - 1
        lo, hi = values.floor().long(), values.ceil().long()
        return torch.lerp(self.opinions(lo), self.opinions(hi), (values - lo).unsqueeze(1))

    def user_interest(self, nodes):
        owners, neighbors, rows = self.user_items.edges(nodes)
        opinion = self.opinion(self.user_items.opinions[rows])
        messages = self.user_messages(torch.cat((self.items(neighbors), opinion), dim=1))
        return self.user_attention(self.users(nodes), owners, messages)

    def user_vectors(self, nodes):
        owners, neighbors, _ = self.social.edges(nodes)
        needed, inverse = torch.unique(torch.cat((nodes, neighbors)), return_inverse=True)
        interest = self.user_interest(needed)[inverse]
        social = self.social_attention(self.users(nodes), owners, interest[len(nodes):])
        return self.user_fusion(torch.cat((interest[:len(nodes)], social), dim=1))

    def item_vectors(self, nodes):
        owners, neighbors, rows = self.item_users.edges(nodes)
        opinion = self.opinion(self.item_users.opinions[rows])
        messages = self.item_messages(torch.cat((self.users(neighbors), opinion), dim=1))
        return self.item_attention(self.items(nodes), owners, messages)

    def score(self, user_vectors, item_vectors):
        return self.decoder(torch.cat((user_vectors, item_vectors), dim=1)).flatten()

    def forward(self, users, items):
        unique_users, u = torch.unique(users, return_inverse=True)
        unique_items, i = torch.unique(items, return_inverse=True)
        return self.score(self.user_vectors(unique_users)[u], self.item_vectors(unique_items)[i])
