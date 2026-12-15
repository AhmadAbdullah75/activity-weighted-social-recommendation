"""Prepare deterministic, disjoint Ciao pair splits and shared ranking inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from pddsr_reproduction.data.audit import load_array
from pddsr_reproduction.utils.io import array_digest, digest, identity, write_json

SEEDS = (42, 2026, 3027)
PARTITIONS = ("train", "validation", "test")
POLICY = "ciao_clean_mean_pairs_per_user_v1"


def clean_pairs(ratings, trust):
    if ratings.ndim != 2 or ratings.shape[1] != 5 or trust.ndim != 2 or trust.shape[1] != 2:
        raise ValueError("Unexpected Ciao input schema")
    uir = ratings[:, [0, 1, 3]]
    if not np.isfinite(uir).all() or not np.isfinite(trust).all():
        raise ValueError("Nonfinite rating or trust input")
    if not np.equal(uir[:, :2], uir[:, :2].astype(np.int64)).all() or not np.equal(trust, trust.astype(np.int64)).all():
        raise ValueError("IDs must be integers")
    valid = (uir[:, 2] >= 1) & (uir[:, 2] <= 5)
    good = uir[valid]
    if not len(good):
        raise ValueError("No valid ratings")
    pairs, inverse, counts = np.unique(
        good[:, :2].astype(np.int64), axis=0, return_inverse=True, return_counts=True
    )
    means = np.bincount(inverse.reshape(-1), weights=good[:, 2]) / counts
    users = np.union1d(pairs[:, 0], trust.astype(np.int64).ravel())
    items = np.unique(pairs[:, 1])
    edges = np.searchsorted(users, trust)
    if len(np.unique(edges, axis=0)) != len(edges) or (edges[:, 0] == edges[:, 1]).any():
        raise ValueError("Ciao trust snapshot no longer matches the no-repeat/no-self policy")
    return dict(
        pairs=np.column_stack((np.searchsorted(users, pairs[:, 0]),
                               np.searchsorted(items, pairs[:, 1]))).astype("<i4"),
        ratings=means.astype("<f8"),
        user_ids=users.astype("<i8"),
        item_ids=items.astype("<i8"),
        edges=edges.astype("<i4"),
        original_out_degree=np.bincount(edges[:, 0], minlength=len(users)).astype("<i4"),
    ), dict(raw_rows=len(uir), zeros_removed=int((uir[:, 2] == 0).sum()),
            invalid_removed=int((~valid).sum()), valid_repeated_rows=int(len(good) - len(pairs)),
            clean_pairs=len(pairs), rating_users=int(len(np.unique(pairs[:, 0]))),
            graph_only_users=int(len(users) - len(np.unique(pairs[:, 0]))),
            items=len(items), directed_edges=len(edges))


def split_pairs(pairs, seed):
    """Stable sorted input; per-user random order, test remainder."""
    rng = np.random.default_rng(seed)
    result = {name: [] for name in PARTITIONS}
    bounds = np.r_[0, np.flatnonzero(np.diff(pairs[:, 0])) + 1, len(pairs)]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        n = int(hi - lo)
        if not n:
            continue
        order = lo + rng.permutation(n)
        if n < 3:
            train, val = 1, 0
        else:
            val = max(1, n // 10)
            train = min(8 * n // 10, n - val - 1)
        for name, rows in zip(PARTITIONS, (order[:train], order[train:train+val], order[train+val:])):
            result[name].extend(rows.tolist())
    return {k: np.sort(np.asarray(v, dtype="<i4")) for k, v in result.items()}


def groups(counts, population):
    """Tertiles by nearest rank, retaining equal counts in the same group."""
    selected = np.sort(counts[population])
    if not len(selected):
        raise ValueError("No training users for tertiles")
    a, b = (int(selected[(j * len(selected) + 2) // 3 - 1]) for j in (1, 2))
    labels = np.where(counts <= a, 0, np.where(counts <= b, 1, 2)).astype("i1")
    # Collapse empty bands; the bands recorded here are the original named bands.
    bands = np.unique(labels[population])
    remap = {int(band): i for i, band in enumerate(bands)}
    return np.asarray([remap.get(int(x), -1) for x in labels], dtype="i1"), [a, b], bands.tolist()


def seed_data(data, seed):
    pairs, ratings = data["pairs"], data["ratings"]
    splits = split_pairs(pairs, seed)
    tr = pairs[splits["train"]]
    n_users, n_items = len(data["user_ids"]), len(data["item_ids"])
    uc = np.bincount(tr[:, 0], minlength=n_users).astype("<i4")
    ic = np.bincount(tr[:, 1], minlength=n_items).astype("<i4")
    active = uc > 0
    catalogue = np.flatnonzero(ic).astype("<i4")
    ag, ac, ab = groups(uc, active)
    dg, dc, db = groups(data["original_out_degree"], active)
    ag[~active] = dg[~active] = -1
    out = dict(**splits, user_activity=uc, item_count=ic, catalogue=catalogue,
               activity_group=ag, degree_group=dg)
    stats = dict(split_pairs={k: len(v) for k, v in splits.items()},
                 split_users={k: len(np.unique(pairs[v, 0])) for k, v in splits.items()},
                 training_catalogue_items=len(catalogue),
                 groups=dict(activity_cutoffs=ac, degree_cutoffs=dc,
                             activity_original_bands=ab, degree_original_bands=db,
                             tau=max(1, ac[0]),
                             training_grid=grid(ag, dg, np.flatnonzero(active))))
    for part in ("validation", "test"):
        rows = splits[part]
        relevant = ratings[rows] >= 4
        warm = ic[pairs[rows, 1]] > 0
        targets = rows[relevant & warm]
        users = np.unique(pairs[targets, 0]).astype("<i4")
        part_users = np.unique(pairs[rows, 0])
        cold_users = np.unique(pairs[rows[relevant & ~warm], 0])
        out[f"{part}_targets"] = targets
        out[f"{part}_users"] = users
        stats[part] = dict(eligible_users=len(users), targets=len(targets),
                           heldout_users=len(part_users), excluded_users=len(part_users)-len(users),
                           cold_item_rows=int((~warm).sum()),
                           relevant_cold_item_rows=int((relevant & ~warm).sum()),
                           users_with_relevant_cold_items=len(cold_users),
                           excluded_users_with_relevant_cold_items=len(np.setdiff1d(cold_users, users)),
                           eligible_grid=grid(ag, dg, users))
    verify_partition(data, out)
    return out, stats


def grid(ag, dg, users):
    return [[int(((ag[users] == a) & (dg[users] == d)).sum())
             for d in range(3)] for a in range(3)]


def verify_partition(data, arrays):
    pairs, ratings = data["pairs"], data["ratings"]
    n_users = len(data["user_ids"])
    combined = np.concatenate([arrays[k] for k in PARTITIONS])
    if not np.array_equal(np.sort(combined), np.arange(len(pairs))):
        raise ValueError("Splits do not cover every clean pair exactly once")
    counts = [np.bincount(pairs[arrays[k], 0], minlength=n_users) for k in PARTITIONS]
    total = sum(counts)
    expected_v = np.where(total >= 3, np.maximum(1, total // 10), 0)
    expected_t = np.where(total >= 3, np.minimum(8 * total // 10, total - expected_v - 1), total > 0)
    if not (np.array_equal(counts[0], expected_t) and np.array_equal(counts[1], expected_v)):
        raise ValueError("Wrong per-user split allocation")
    ic = np.bincount(pairs[arrays["train"], 1], minlength=len(data["item_ids"]))
    if not (np.array_equal(ic, arrays["item_count"]) and
            np.array_equal(counts[0], arrays["user_activity"]) and
            np.array_equal(np.flatnonzero(ic), arrays["catalogue"])):
        raise ValueError("Training-only counts or catalogue mismatch")
    for part in ("validation", "test"):
        rows = arrays[part]
        expected = rows[(ratings[rows] >= 4) & (ic[pairs[rows, 1]] > 0)]
        if not (np.array_equal(expected, arrays[f"{part}_targets"]) and
                np.array_equal(np.unique(pairs[expected, 0]), arrays[f"{part}_users"])):
            raise ValueError(f"{part} targets mismatch")


def write_arrays(folder, arrays, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "arrays.writing.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(folder / "arrays.npz")
    manifest = dict(metadata, logical_hashes={k: array_digest(v) for k, v in arrays.items()})
    manifest["artifact_id"] = identity(manifest)
    manifest["archive_sha256"] = digest(folder / "arrays.npz")
    write_json(folder / "manifest.json", manifest)
    return manifest


def read_arrays(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    signed = {k: v for k, v in manifest.items() if k not in ("artifact_id", "archive_sha256")}
    if identity(signed) != manifest["artifact_id"] or digest(folder / "arrays.npz") != manifest["archive_sha256"]:
        raise ValueError(f"Artifact identity mismatch in {folder}")
    with np.load(folder / "arrays.npz", allow_pickle=False) as z:
        arrays = dict(z)
    if {k: array_digest(v) for k, v in arrays.items()} != manifest["logical_hashes"]:
        raise ValueError(f"Array hashes mismatch in {folder}")
    return arrays, manifest


def prepare(root):
    root = Path(root)
    reference = json.loads((root / "reference/portable_inputs.json").read_text())["raw_files"]
    paths = {k: f"Dataset/ciao/{k}.mat" for k in ("rating", "trustnetwork")}
    hashes = {k: digest(root / p) for k, p in paths.items()}
    if any(hashes[k] != reference[p]["sha256"] for k, p in paths.items()):
        raise ValueError("Original Ciao file hash mismatch")
    data, counts = clean_pairs(*(load_array(root / p, k) for k, p in paths.items()))
    if (counts["clean_pairs"], counts["zeros_removed"], counts["valid_repeated_rows"]) != (282619, 34, 1433):
        raise ValueError("Clean counts differ from Phase 1 audit")
    out = root / "outputs/track_b/ciao"
    common = write_arrays(out / "common", data, dict(policy=POLICY, raw_sha256=hashes, counts=counts))
    summary = dict(policy=POLICY, counts=counts, common_id=common["artifact_id"], seeds={})
    for seed in SEEDS:
        arrays, stats = seed_data(data, seed)
        m = write_arrays(out / f"seed_{seed}", arrays, dict(policy=POLICY, seed=seed,
                                                           common_id=common["artifact_id"], stats=stats))
        summary["seeds"][str(seed)] = dict(id=m["artifact_id"], **stats)
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(json.dumps(prepare(args.root), indent=2))
