import json
from pathlib import Path
import numpy as np
import torch
from .metrics import rating_metrics, ranking_metrics, positive_ranks
from ..utils import digest


@torch.no_grad()
def representation_cache(model, graph, batch=256):
    model.eval()
    def compute(n, function):
        return torch.cat([function(np.arange(a, min(a+batch, n)), graph)
                          for a in range(0, n, batch)])
    return compute(graph.n_users, model.user_offsets), compute(graph.n_items, model.item_offsets)


@torch.no_grad()
def score_cached(model, users, items, cache, chunk=4096):
    results = []
    for a in range(0, len(users), chunk):
        u, i = users[a:a+chunk], items[a:a+chunk]
        score = model.score_representations(u, i, cache[0][model.tensor(u)], cache[1][model.tensor(i)])
        results.append(score.cpu().numpy())
    return np.concatenate(results) if results else np.empty(0)


def load_candidates(root, dataset, partition, preparation_id):
    folder = Path(root)/'outputs/candidates'/dataset
    manifest = json.loads((folder/f'{partition}.json').read_text())
    if (manifest['dataset'], manifest['partition'], manifest['preparation_id']) != (dataset, partition, preparation_id):
        raise ValueError('Candidate dataset/split mismatch')
    if 'artifact_sha256' in manifest and digest(folder/f'{partition}.npz') != manifest['artifact_sha256']:
        raise ValueError('Candidate content hash mismatch')
    with np.load(folder/f'{partition}.npz', allow_pickle=False) as x:
        return x['rows'], x['candidates'], manifest


@torch.no_grad()
def evaluate(model, graph, data, rows, candidate_rows, candidates, cache=None, execution=None):
    from ..utils.execution import execution_settings
    settings = execution_settings(execution)
    if not len(candidate_rows):
        raise ValueError('No eligible ranking cases; cannot select by NDCG')
    if cache is None:
        cache = representation_cache(model, graph,settings['representation_batch'])
    rating = data['ratings'][rows]
    predicted = score_cached(model, rating[:, 0], rating[:, 1], cache,settings['score_chunk'])
    metrics = rating_metrics(rating[:, 2], predicted)
    ranks = []
    for a in range(0, len(candidate_rows), settings['candidate_batch']):
        batch_rows = candidate_rows[a:a+settings['candidate_batch']]
        items = candidates[a:a+settings['candidate_batch']]
        users = np.repeat(data['ratings'][batch_rows, 0], items.shape[1])
        scores = score_cached(model, users, items.ravel(), cache,settings['score_chunk']).reshape(items.shape)
        ranks.append(positive_ranks(scores, items))
    if ranks:
        metrics.update(ranking_metrics(np.concatenate(ranks)))
    metrics['rating_cases'] = len(rows)
    metrics['ranking_cases'] = len(candidate_rows)
    return metrics
