import numpy as np


def rating_metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or not actual.size:
        raise ValueError('Rating vectors must be nonempty with identical shape')
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError('Nonfinite ratings/predictions')
    err = actual.astype(np.float64) - predicted.astype(np.float64)
    return {'MAE': float(np.abs(err).mean()), 'RMSE': float(np.sqrt(np.square(err).mean()))}


def positive_ranks(scores, candidates):
    """Column zero is the target. Stable ties use ascending item ID, never label."""
    scores, candidates = np.asarray(scores), np.asarray(candidates)
    if scores.shape != candidates.shape or not np.isfinite(scores).all():
        raise ValueError('Invalid candidate scores')
    better = scores[:, 1:] > scores[:, :1]
    tied_before = (scores[:, 1:] == scores[:, :1]) & (candidates[:, 1:] < candidates[:, :1])
    return 1 + np.sum(better | tied_before, axis=1)


def ranking_metrics(ranks, ks=(10, 20)):
    ranks = np.asarray(ranks)
    if not ranks.size or (ranks < 1).any():
        raise ValueError('Positive ranks required')
    result = {}
    for k in ks:
        hit = (ranks <= k).astype(float)
        ndcg = hit / np.log2(ranks + 1)
        result.update({f'Recall@{k}': float(hit.mean()), f'Precision@{k}': float(hit.mean()/k),
            f'MAP@{k}': float((hit/ranks).mean()), f'NDCG_standard@{k}': float(ndcg.mean()),
            f'NDCG_literal@{k}': float(ndcg.mean()/np.sum(1/np.log2(np.arange(1, k+1)+1)))})
    return result
