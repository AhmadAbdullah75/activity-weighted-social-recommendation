"""Shared multi-positive full-catalogue ranking for the controlled Ciao study."""
import numpy as np
from .data import PARTITIONS


def user_candidates(data, arrays, partition, user):
    """Mask all known pairs except this partition's warm, relevant targets."""
    if partition not in ("validation", "test"):
        raise ValueError("Only held-out partitions can be ranked")
    pairs = data["pairs"]
    targets = pairs[arrays[f"{partition}_targets"], 1]
    targets = targets[pairs[arrays[f"{partition}_targets"], 0] == user]
    if not len(targets):
        raise ValueError("No relevant warm target")
    lo, hi = np.searchsorted(pairs[:, 0], [user, user + 1])
    known = pairs[lo:hi, 1]
    negatives = np.setdiff1d(arrays["catalogue"], known, assume_unique=True)
    return np.sort(np.concatenate([negatives, targets])), targets


def top_items(user, candidates, score, k=20, chunk=4096):
    """Keep only k item/score pairs between chunks; ascending item ID breaks ties.

    score(user_id, item_ids) must return one finite score per input item.
    """
    if k < 1 or chunk < 1 or not len(candidates):
        raise ValueError("k, chunk and candidate count must be positive")
    best_ids = np.empty(0, dtype=candidates.dtype)
    best_scores = np.empty(0, dtype=np.float64)
    for start in range(0, len(candidates), chunk):
        items = candidates[start:start + chunk]
        scores = np.asarray(score(user, items), dtype=np.float64)
        if scores.shape != items.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per candidate")
        ids = np.r_[best_ids, items]
        values = np.r_[best_scores, scores]
        keep = np.lexsort((ids, -values))[:k]
        best_ids, best_scores = ids[keep], values[keep]
    return best_ids


def user_metrics(ranked, targets, cutoffs=(10, 20)):
    if not len(targets) or not cutoffs or min(cutoffs) < 1:
        raise ValueError("Targets and positive cutoffs are required")
    result = {}
    for k in cutoffs:
        hits = np.isin(ranked[:k], targets)
        positions = np.arange(1, len(hits) + 1)
        ideal_size = min(k, len(targets))
        result[f"recall@{k}"] = float(hits.sum() / len(targets))
        result[f"precision@{k}"] = float(hits.sum() / k)
        result[f"map@{k}"] = float(np.sum(hits * hits.cumsum() / positions) / ideal_size)
        result[f"ndcg@{k}"] = float(
            np.sum(hits / np.log2(positions + 1)) /
            np.sum(1 / np.log2(np.arange(2, ideal_size + 2)))
        )
    return result


def full_ranking(data, arrays, partition, score, *, chunk=4096, users=None, include_ranked=False):
    """Evaluate every eligible user unless an explicit diagnostic subset is passed."""
    if partition not in ("validation", "test"):
        raise ValueError("Only held-out partitions can be ranked")
    eligible = arrays[f"{partition}_users"]
    if users is None:
        users = eligible
    elif partition == "test":
        raise ValueError("Final full ranking must use every eligible test user")
    users = np.asarray(users)
    if (not len(users) or len(np.unique(users)) != len(users) or
            not np.isin(users, eligible).all()):
        raise ValueError("Invalid evaluation user set")
    # Index targets once, rather than scanning all held-out targets per user.
    pairs = data["pairs"]
    target_pairs = pairs[arrays[f"{partition}_targets"]]
    rows = []
    for u in users:
        lo, hi = np.searchsorted(pairs[:, 0], [u, u + 1])
        a, b = np.searchsorted(target_pairs[:, 0], [u, u + 1])
        targets = target_pairs[a:b, 1]
        negatives = np.setdiff1d(arrays["catalogue"], pairs[lo:hi, 1], assume_unique=True)
        candidates = np.r_[negatives, targets]
        ranked = top_items(int(u), candidates, score, chunk=chunk)
        rows.append(dict(user=int(u), candidates=len(candidates), targets=len(targets),
                         activity_group=int(arrays["activity_group"][u]),
                         degree_group=int(arrays["degree_group"][u]),
                         **user_metrics(ranked, targets)))
        if include_ranked:
            rows[-1]["ranked_items"] = ranked.tolist()
    metrics = {key: float(np.mean([r[key] for r in rows]))
               for key in rows[0] if "@" in key}
    return dict(partition=partition, population="full" if len(users) == len(eligible) else "subset",
                eligible_users=len(eligible), evaluated_users=len(users), metrics=metrics, per_user=rows)


def sampled_candidates(data, arrays, partition, seed, negative_count):
    """One shared multi-positive candidate list per eligible user, without replacement."""
    if partition not in PARTITIONS[1:] or negative_count not in (99, 1000):
        raise ValueError("Expected validation/test and a 99/1000 negative budget")
    users = arrays[f"{partition}_users"]
    rng = np.random.default_rng(seed)
    flat, offsets = [], [0]
    for u in users:
        candidates, targets = user_candidates(data, arrays, partition, u)
        negatives = np.setdiff1d(candidates, targets, assume_unique=True)
        chosen = rng.choice(negatives, min(negative_count, len(negatives)), replace=False)
        row = np.sort(np.r_[targets, chosen]).astype("<i4")
        flat.append(row)
        offsets.append(offsets[-1] + len(row))
    return dict(users=users.copy(), offsets=np.asarray(offsets, dtype="<i8"),
                items=np.concatenate(flat) if flat else np.empty(0, dtype="<i4"))
