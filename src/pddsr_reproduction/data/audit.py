"""No mutations of supplied files. Semantics require the release README."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat, whosmat
from scipy.sparse import issparse
from ..utils import digest, write_json

DATASETS = ('ciao', 'epinions')


def load_array(path, name):
    path = Path(path)
    header = path.read_bytes()[:128]
    if header.startswith(b'\x89HDF') or b'MATLAB 7.3' in header:
        raise ValueError('MATLAB v7.3/HDF5 detected; install h5py and implement dimension-aware loading before use')
    variables = whosmat(path)
    if name not in {v[0] for v in variables}:
        raise ValueError(f'{path}: expected variable {name!r}; found {variables}')
    return loadmat(path, variable_names=[name])[name]


def file_audit(path, root, name):
    arr = load_array(path, name)
    values = arr.data if issparse(arr) else arr
    finite = values[np.isfinite(values)]
    report = dict(absolute_path=str(path.resolve()), relative_path=path.relative_to(root).as_posix(),
                  bytes=path.stat().st_size, sha256=digest(path),
                  matlab_header=path.read_bytes()[:116].decode('ascii', errors='replace').strip(),
                  variables=whosmat(path), shape=arr.shape, dtype=str(arr.dtype), sparse=issparse(arr),
                  nonfinite=int(np.size(values)-finite.size), minimum=float(finite.min()), maximum=float(finite.max()))
    if not issparse(arr):
        report['columns'] = [dict(minimum=float(c.min()), maximum=float(c.max()), distinct=len(np.unique(c))) for c in arr.T]
    return arr, report


def ids(values):
    values = np.unique(values)
    return dict(count=len(values), minimum=int(values.min()), maximum=int(values.max()),
                gaps_in_range=int(values.max()-values.min()+1-len(values)), zero_present=bool(0 in values))


def audit_dataset(root, dataset):
    root = Path(root)
    r, rm = file_audit(root/'Dataset'/dataset/'rating.mat', root, 'rating')
    t, tm = file_audit(root/'Dataset'/dataset/'trustnetwork.mat', root, 'trustnetwork')
    expected_columns = 5 if dataset == 'ciao' else 4
    if r.ndim != 2 or r.shape[1] != expected_columns or t.ndim != 2 or t.shape[1] != 2:
        raise ValueError('Unexpected dataset-specific schema; do not infer column meanings')
    ru, ri, gu = np.unique(r[:, 0]), np.unique(r[:, 1]), np.unique(t)
    vals, counts = np.unique(r[:, 3], return_counts=True)
    valid = r[(r[:, 3] >= 1) & (r[:, 3] <= 5)]
    report = dict(dataset=dataset, files=dict(rating=rm, trustnetwork=tm),
                  schema_status='Ciao five-column documented release' if dataset == 'ciao' else 'Epinions four-column structural match; release provenance unresolved',
                  rating_columns=['user', 'product', 'category', 'rating'] + (['helpfulness'] if dataset == 'ciao' else []),
                  trust_direction='column 1 trusts column 2; outgoing neighbor supplies message to column 1',
                  rating_rows=len(r), rating_users=ids(r[:, 0]), rating_items=ids(r[:, 1]),
                  graph_users=ids(t.ravel()), rating_distribution=dict(zip(map(str, vals.tolist()), counts.tolist())),
                  zero_ratings=int((r[:, 3] == 0).sum()), out_of_range_ratings=int(((r[:, 3] < 1) | (r[:, 3] > 5)).sum()),
                  exact_duplicate_rating_rows=len(r)-len(np.unique(r, axis=0)),
                  repeated_user_item_occurrences=len(r)-len(np.unique(r[:, :2], axis=0)),
                  trust_rows=len(t), duplicate_trust_edges=len(t)-len(np.unique(t, axis=0)),
                  self_trust_edges=int((t[:, 0] == t[:, 1]).sum()),
                  rating_only_users=len(np.setdiff1d(ru, gu)), graph_only_users=len(np.setdiff1d(gu, ru)),
                  node_overlap=len(np.intersect1d(ru, gu)),
                  reference_only_1_to_5=dict(rows=len(valid), users=len(np.unique(valid[:, 0])),
                       items=len(np.unique(valid[:, 1])), unique_pairs=len(np.unique(valid[:, :2], axis=0))))
    write_json(root/'outputs/data_audit'/f'{dataset}.json', report)
    return report, r, t


def audit_all(root):
    results = {d: audit_dataset(root, d) for d in DATASETS}
    comparison = {}
    for kind, index in [('rating', 1), ('trustnetwork', 2)]:
        a, b = (results[d][index] for d in DATASETS)
        comparison[kind] = dict(sha256_equal=results['ciao'][0]['files'][kind]['sha256'] == results['epinions'][0]['files'][kind]['sha256'],
            shapes=[list(a.shape), list(b.shape)], loaded_content_equal=bool(np.array_equal(a, b)),
            sorted_rows_equal=bool(a.shape == b.shape and np.array_equal(np.unique(a, axis=0), np.unique(b, axis=0))))
    write_json(Path(root)/'outputs/data_audit/cross_dataset_check.json', comparison)
    return {d: results[d][0] for d in DATASETS}
