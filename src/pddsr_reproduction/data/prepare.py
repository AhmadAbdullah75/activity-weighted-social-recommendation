"""Approved raw-row reconstruction. No implicit filtering/dedup of ratings."""
import json
from pathlib import Path
import numpy as np
from ..utils import digest, identity, write_json
from .audit import load_array

POLICY = 'raw_rows_v1_all_ratings_unique_directed_trust_keep_self'


def split_rows(n, seed):
    # NumPy1.x default integers are int32 on Windows and int64 on Linux.
    # Keep the original published experiment artifact representation explicitly;
    # this cast preserves every permutation value/order and existing references.
    if n > np.iinfo(np.int32).max:
        raise ValueError('This split artifact format supports at most int32 row indices')
    order = np.random.default_rng(seed).permutation(n).astype(np.int32)
    a, b = int(.8*n), int(.1*n)
    return dict(train=order[:a], validation=order[a:a+b], test=order[a+b:])


def training_statistics(ratings, train, n_users, n_items):
    u, i, r = ratings[train].T
    u, i = u.astype(np.int64), i.astype(np.int64)
    global_mean = float(r.mean())
    def means(index, n):
        count = np.bincount(index, minlength=n)
        result = np.full(n, global_mean, dtype=np.float64)
        np.divide(np.bincount(index, weights=r, minlength=n), count, out=result, where=count > 0)
        return result.astype(np.float32), count
    um, uc = means(u, n_users)
    im, ic = means(i, n_items)
    # Compute categorical differences in float64 to avoid an artificial extra bin
    # from float32 means close to integer boundaries.
    def exact_mean(index, n):
        count = np.bincount(index, minlength=n)
        result = np.full(n, global_mean)
        np.divide(np.bincount(index, weights=r, minlength=n), count, out=result, where=count > 0)
        return result
    ub = np.ceil(np.abs(r - exact_mean(i, n_items)[i])).astype(np.int64)
    ib = np.ceil(np.abs(r - exact_mean(u, n_users)[u])).astype(np.int64)
    return um, im, uc, ic, ub, ib


def prepare(root, dataset, seed=42):
    root = Path(root)
    rp, tp = (root/'Dataset'/dataset/f'{x}.mat' for x in ['rating', 'trustnetwork'])
    raw, trust = load_array(rp, 'rating'), load_array(tp, 'trustnetwork')
    if raw.shape[1] != (5 if dataset == 'ciao' else 4):
        raise ValueError('Unexpected schema')
    ratings = raw[:, [0, 1, 3]].astype(np.int64)
    user_ids = np.union1d(ratings[:, 0], trust.ravel())
    item_ids = np.unique(ratings[:, 1])
    ratings[:, 0] = np.searchsorted(user_ids, ratings[:, 0])
    ratings[:, 1] = np.searchsorted(item_ids, ratings[:, 1])
    edges = np.unique(np.searchsorted(user_ids, trust), axis=0).astype(np.int64)
    splits = split_rows(len(ratings), seed)
    info = dict(dataset=dataset, policy=POLICY, split_seed=seed,
        input_hashes=dict(rating=digest(rp), trustnetwork=digest(tp)))
    info['preparation_id'] = identity(info)
    keys = ratings[:, 0] * len(item_ids) + ratings[:, 1]
    pairsets = {k: np.unique(keys[v]) for k, v in splits.items()}
    info['split_counts'] = {k: len(v) for k, v in splits.items()}
    info['zero_rating_allocation'] = {k: int((ratings[v, 2] == 0).sum()) for k, v in splits.items()}
    info['overlap_unique_pairs'] = {f'{a}_{b}': len(np.intersect1d(pairsets[a], pairsets[b]))
        for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]}
    stats = training_statistics(ratings, splits['train'], len(user_ids), len(item_ids))
    um, im, uc, ic, ub, ib = stats
    info['counts'] = dict(rating_rows=len(ratings), users=len(user_ids), items=len(item_ids),
        trust_rows_supplied=len(trust), unique_trust_edges=len(edges), self_edges=int((edges[:, 0] == edges[:, 1]).sum()),
        train_catalogue_items=int((ic > 0).sum()))
    info['heldout'] = {}
    for partition in ['validation', 'test']:
        x = ratings[splits[partition]]
        info['heldout'][partition] = dict(rows=len(x), cold_user_cases=int((uc[x[:, 0]] == 0).sum()),
            cold_item_cases=int((ic[x[:, 1]] == 0).sum()),
            positives_already_in_training=int(np.isin(keys[splits[partition]], pairsets['train']).sum()),
            repeated_pair_cases=len(x)-len(pairsets[partition]))
    info['feature_provenance'] = 'means, bias categories, confidence histories and catalogue from training rows only'
    out = root/'outputs/processed'/dataset
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'data.npz', ratings=ratings, edges=edges, user_ids=user_ids, item_ids=item_ids,
                        user_mean=um, item_mean=im, user_count=uc, item_count=ic, user_bias=ub, item_bias=ib)
    split_path = root/'outputs/splits'/dataset
    split_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(split_path/'indices.npz', **splits)
    info['artifact_hashes'] = dict(processed=digest(out/'data.npz'),splits=digest(split_path/'indices.npz'))
    write_json(split_path/'manifest.json', info)
    write_json(out/'manifest.json', info)
    return info


def load_prepared(root, dataset):
    root = Path(root)
    info = json.loads((root/'outputs/processed'/dataset/'manifest.json').read_text())
    if info['dataset'] != dataset:
        raise ValueError('Cross-dataset manifest mismatch')
    for kind, path in [('processed',root/'outputs/processed'/dataset/'data.npz'),
                       ('splits',root/'outputs/splits'/dataset/'indices.npz')]:
        if 'artifact_hashes' in info and digest(path) != info['artifact_hashes'][kind]:
            raise ValueError('Prepared/split artifact hash mismatch')
    for name, h in info['input_hashes'].items():
        if digest(root/'Dataset'/dataset/f'{name}.mat') != h:
            raise ValueError('Input hash changed; rerun preparation')
    with np.load(root/'outputs/processed'/dataset/'data.npz', allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    with np.load(root/'outputs/splits'/dataset/'indices.npz', allow_pickle=False) as f:
        splits = {k: f[k] for k in f.files}
    return data, splits, info


class RowIndex:
    """Ragged full row indices. Never truncate high-degree nodes."""
    def __init__(self, owners, size):
        self.order = np.argsort(owners, kind='stable')
        self.ptr = np.r_[0, np.bincount(owners, minlength=size).cumsum()]

    def get(self, owners):
        owners = np.asarray(owners, dtype=np.int64)
        counts = self.ptr[owners+1] - self.ptr[owners]
        groups = np.repeat(np.arange(len(owners)), counts)
        if not len(groups):
            return np.empty(0, dtype=np.int64), groups
        offsets = np.repeat(self.ptr[owners] - np.r_[0, counts.cumsum()[:-1]], counts)
        positions = np.arange(len(groups)) + offsets
        return self.order[positions], groups
