import numpy as np
import torch
from torch import nn
from ..data.prepare import RowIndex
from .components import AttentionPool, initialize_uniform
from .confidence import HistoryConfidence


class TrainingGraph:
    """CPU ragged edge indices; only requested complete neighborhoods go to device."""
    def __init__(self, data, splits, history_order='item_id'):
        self.n_users, self.n_items = len(data['user_ids']), len(data['item_ids'])
        self.train = data['ratings'][splits['train']]
        self.ur = RowIndex(self.train[:, 0], self.n_users)
        self.ir = RowIndex(self.train[:, 1], self.n_items)
        self.edges = data['edges']
        self.set_retained(np.ones(len(self.edges), dtype=bool))
        self.histories = []
        for u in range(self.n_users):
            rows = self.ur.order[self.ur.ptr[u]:self.ur.ptr[u+1]]
            if history_order == 'item_id':
                rows = rows[np.argsort(self.train[rows, 1], kind='stable')]
            elif history_order != 'split_order':
                raise ValueError(history_order)
            self.histories.append(self.train[rows, 1].copy())

    def set_retained(self, mask):
        self.retained_mask = np.asarray(mask, dtype=bool)
        self.social = self.edges[self.retained_mask]
        self.sr = RowIndex(self.social[:, 0], self.n_users)


class PDDSR(nn.Module):
    def __init__(self, data, config):
        super().__init__()
        self.config = config
        d = config['dimension']
        self.user_embedding = nn.Embedding(len(data['user_ids']), d)
        self.item_embedding = nn.Embedding(len(data['item_ids']), d)
        self.user_bias_embedding = nn.Embedding(6, d)
        self.item_bias_embedding = nn.Embedding(6, d)
        self.user_mlp = nn.Sequential(nn.Linear(2*d, d), nn.ReLU(), nn.Linear(d, d))
        self.item_mlp = nn.Sequential(nn.Linear(2*d, d), nn.ReLU(), nn.Linear(d, d))
        self.user_pool, self.item_pool, self.social_pool = (AttentionPool(d) for _ in range(3))
        self.fuse = nn.Linear(2*d, d)
        self.predictor = nn.Sequential(nn.Linear(2*d, d), nn.Sigmoid(), nn.Linear(d, d),
                                       nn.Sigmoid(), nn.Linear(d, 1, bias=False))
        self.confidence = HistoryConfidence(d, config['transformer'])
        for name in ('user_mean', 'item_mean'):
            self.register_buffer(name, torch.as_tensor(data[name], dtype=torch.float32))
        for name in ('user_bias', 'item_bias'):
            self.register_buffer(name, torch.as_tensor(data[name], dtype=torch.long))
        initialize_uniform(self)

    @property
    def device(self):
        return self.user_embedding.weight.device

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.long)

    def interaction_offsets(self, users, graph):
        rows, groups = graph.ur.get(users)
        items = graph.train[rows, 1]
        x = self.user_mlp(torch.cat((self.item_embedding(self.tensor(items)),
            self.user_bias_embedding(self.user_bias[self.tensor(rows)])), dim=-1))
        return self.user_pool(x, self.user_embedding(self.tensor(users)), self.tensor(groups))

    def item_offsets(self, items, graph):
        rows, groups = graph.ir.get(items)
        users = graph.train[rows, 0]
        y = self.item_mlp(torch.cat((self.user_embedding(self.tensor(users)),
            self.item_bias_embedding(self.item_bias[self.tensor(rows)])), dim=-1))
        return self.item_pool(y, self.item_embedding(self.tensor(items)), self.tensor(groups))

    def user_offsets(self, users, graph):
        social_rows, groups = graph.sr.get(users)
        friends = graph.social[social_rows, 1]
        all_users = np.union1d(users, friends)
        hR = self.interaction_offsets(all_users, graph)
        own = hR[self.tensor(np.searchsorted(all_users, users))]
        neighbor = hR[self.tensor(np.searchsorted(all_users, friends))]
        hS = self.social_pool(neighbor, self.user_embedding(self.tensor(users)), self.tensor(groups))
        return torch.sigmoid(self.fuse(torch.cat((own, hS), dim=-1)))

    def score(self, users, items, graph):
        users, items = np.asarray(users), np.asarray(items)
        unique_u, inv_u = np.unique(users, return_inverse=True)
        unique_i, inv_i = np.unique(items, return_inverse=True)
        u = self.user_offsets(unique_u, graph)[self.tensor(inv_u)]
        i = self.item_offsets(unique_i, graph)[self.tensor(inv_i)]
        return self.score_representations(users, items, u, i)

    def score_representations(self, users, items, u, i):
        base = self.config['c']/2*(self.user_mean[self.tensor(users)] + self.item_mean[self.tensor(items)])
        return base + self.predictor(torch.cat((u, i), dim=-1)).squeeze(-1)
