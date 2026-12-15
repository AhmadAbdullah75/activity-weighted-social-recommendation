from pathlib import Path
import numpy as np
from ..utils import identity, write_json, digest
from ..utils.io import array_digest


def candidate_identity(manifest):
    return identity({k:v for k,v in manifest.items() if k not in ['candidate_id','artifact_sha256']})
from ..data.prepare import RowIndex


def known_sets(ratings, n_users):
    index = RowIndex(ratings[:, 0], n_users)
    return [set(ratings[index.order[index.ptr[u]:index.ptr[u+1]], 1].tolist()) for u in range(n_users)]


def sample_negative(rng, universe, excluded, count):
    """Uniform without replacement; rejection is efficient for sparse catalogues."""
    if len(universe) - sum(int(i in excluded) for i in universe) < count:
        raise ValueError('Insufficient distinct unobserved catalogue items')
    selected = set()
    while len(selected) < count:
        draws = rng.choice(universe, size=max(8, 2*(count-len(selected))), replace=True)
        for x in draws:
            x = int(x)
            if x not in excluded:
                selected.add(x)
            if len(selected) == count:
                break
    return np.array(sorted(selected), dtype=np.int64)


def make_candidates(root, dataset, data, splits, info, partition, seed=42):
    if partition not in ('validation', 'test'):
        raise ValueError(partition)
    rng = np.random.default_rng(seed)
    known = known_sets(data['ratings'], len(data['user_ids']))
    catalogue = np.flatnonzero(data['item_count'] > 0)
    # Restrict known-set counts to catalogue once, avoiding a catalogue scan per case.
    cat_set = set(catalogue.tolist())
    eligible = np.array([len(catalogue)-len(s & cat_set) >= 99 for s in known])
    rows = splits[partition]
    rows = rows[eligible[data['ratings'][rows, 0]]]
    candidates = np.empty((len(rows), 100), dtype=np.int32)
    for j, row in enumerate(rows):
        u, i, _ = data['ratings'][row]
        candidates[j, 0] = i
        chosen = set()
        while len(chosen) < 99:
            for x in rng.choice(catalogue, size=200):
                x = int(x)
                if x not in known[u]:
                    chosen.add(x)
                if len(chosen) == 99:
                    break
        candidates[j, 1:] = sorted(chosen)
    manifest = dict(dataset=dataset, preparation_id=info['preparation_id'], partition=partition, seed=seed,
        policy='one_case_per_row_99_distinct_train_catalogue_negatives_exclude_all_known_v1',
        evaluation_cases=len(rows), excluded_cases=len(splits[partition])-len(rows),
        positive_definition='every held-out observed row including zeros; repeats weighted as separate cases',
        negative_universe='TRAIN item catalogue', exclusion='all known interactions; evaluation ONLY')
    out = Path(root)/'outputs/candidates'/dataset
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/f'{partition}.npz', rows=rows, candidates=candidates)
    manifest['artifact_sha256'] = digest(out/f'{partition}.npz')
    manifest['logical_arrays'] = dict(rows=array_digest(rows),candidates=array_digest(candidates))
    manifest['candidate_id'] = candidate_identity(manifest)
    write_json(out/f'{partition}.json', manifest)
    return manifest
