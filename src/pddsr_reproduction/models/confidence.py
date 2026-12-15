"""Eq.14: configurable APPROVED reconstruction, not recovered author internals."""
import math
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def masked_pool(tokens, valid, mode='mean'):
    if mode == 'mean':
        return (tokens * valid.unsqueeze(-1)).sum(1) / valid.sum(1).clamp_min(1).unsqueeze(-1)
    if mode == 'max':
        out = tokens.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        return torch.where(valid.any(1, keepdim=True), out, torch.zeros_like(out))
    raise ValueError(mode)


class HistoryConfidence(nn.Module):
    def __init__(self, d, config):
        super().__init__()
        self.config = dict(config)  # packing overrides must not mutate scientific configuration
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=config['heads'],
            dim_feedforward=config['feedforward'], dropout=config['dropout'],
            activation='relu', batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, config['layers'], enable_nested_tensor=False)
        self.readout = nn.Linear(2*d, 1)

    def encode_tokens(self, tokens, valid):
        """Masks keys AND pooled outputs; empty histories return zero."""
        safe = valid.clone()
        safe[~safe.any(1), 0] = True  # avoid all-masked attention NaNs
        if self.config['positional'] == 'sinusoidal':
            length, d = tokens.shape[1:]
            position = torch.arange(length, device=tokens.device, dtype=tokens.dtype)[:, None]
            freq = torch.exp(torch.arange(0, d, 2, device=tokens.device, dtype=tokens.dtype)*(-math.log(10000)/d))
            pe = torch.zeros((length, d), device=tokens.device, dtype=tokens.dtype)
            pe[:, 0::2] = torch.sin(position * freq)
            pe[:, 1::2] = torch.cos(position * freq[:pe[:, 1::2].shape[1]])
            tokens = tokens + pe
        elif self.config['positional'] != 'none':
            raise ValueError('Unknown positional encoding')
        output = self.encoder(tokens, src_key_padding_mask=~safe)
        return masked_pool(output, valid, self.config['pooling'])

    def encode_histories(self, users, graph, item_embedding):
        """Length-bucketed exact full attention. No history truncation or sampling."""
        device = item_embedding.weight.device
        lengths = np.array([len(graph.histories[int(u)]) for u in users])
        order = np.argsort(lengths, kind='stable')
        outputs, positions = [], []
        start = 0
        budget = self.config['attention_cells']
        while start < len(order):
            end = start+1
            maximum = max(1, lengths[order[start]])
            while end < len(order):
                nxt = max(1, lengths[order[end]])
                if (end-start+1)*nxt*nxt > budget or end-start >= self.config['history_batch']:
                    break
                maximum, end = nxt, end+1
            batch_positions = order[start:end]
            item_ids = np.zeros((len(batch_positions), maximum), dtype=np.int64)
            valid = np.zeros_like(item_ids, dtype=bool)
            for j, pos in enumerate(batch_positions):
                history = graph.histories[int(users[pos])]
                item_ids[j, :len(history)] = history
                valid[j, :len(history)] = True
            ids = torch.as_tensor(item_ids, device=device)
            mask = torch.as_tensor(valid, device=device)
            tokens = item_embedding(ids)
            if self.training and self.config['checkpoint_attention']:
                pooled = checkpoint(self.encode_tokens, tokens, mask, use_reentrant=False)
            else:
                pooled = self.encode_tokens(tokens, mask)
            outputs.append(pooled)
            positions.extend(batch_positions.tolist())
            start = end
        if not outputs:
            return item_embedding.weight.new_empty((0, item_embedding.embedding_dim))
        joined = torch.cat(outputs)
        inverse = torch.as_tensor(np.argsort(positions), device=device)
        return joined[inverse]

    def forward(self, pairs, graph, item_embedding):
        pairs = np.asarray(pairs, dtype=np.int64)
        unique, inverse = np.unique(pairs, return_inverse=True)
        encoded = self.encode_histories(unique, graph, item_embedding)
        pair_tokens = encoded[torch.as_tensor(inverse, device=encoded.device)].reshape(len(pairs), -1)
        return self.readout(pair_tokens).squeeze(-1)
