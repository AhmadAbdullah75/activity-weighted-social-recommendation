"""Prepare auditable training sparsity and synthetic-edge robustness scenarios."""
import numpy as np

SCENARIOS = ("ratings_drop25", "ratings_drop50", "edges_add10", "edges_add30")


def deletion_order(pairs, train, seed):
    """Protect one uniformly chosen training pair per user, then shuffle the rest."""
    train = np.asarray(train)
    if train.ndim != 1 or not len(train) or len(np.unique(train)) != len(train):
        raise ValueError("A nonempty unique training row list is required")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 250050]))
    owners = pairs[train, 0]
    order = np.argsort(owners, kind="stable")
    sorted_owners = owners[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_owners)) + 1, len(order)]
    protected = np.zeros(len(train), dtype=bool)
    for lo, hi in zip(starts[:-1], starts[1:]):
        protected[order[rng.integers(lo, hi)]] = True
    return rng.permutation(train[~protected])


def added_edge_order(edges, users, count, seed):
    """Uniform missing directed pairs by rejection, with no self or duplicate links."""
    edges = np.asarray(edges)
    if edges.ndim != 2 or edges.shape[1] != 2 or users < 1 or count < 0:
        raise ValueError("Invalid graph or addition count")
    existing = set((edges[:, 0].astype(np.int64) * users + edges[:, 1]).tolist())
    if len(existing) != len(edges) or (edges[:, 0] == edges[:, 1]).any():
        raise ValueError("Expected unique, non-self original trust links")
    capacity = users * (users - 1) - len(existing)
    if count > capacity:
        raise ValueError("Too few missing directed pairs for the requested additions")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 103030]))
    result = []
    while len(result) < count:
        candidates = rng.integers(0, users, size=(max(16, 2*(count-len(result))), 2))
        for source, target in candidates:
            code = int(source) * users + int(target)
            if source == target or code in existing:
                continue
            existing.add(code)
            result.append((int(source), int(target)))
            if len(result) == count:
                break
    return np.asarray(result, dtype=edges.dtype).reshape(-1, 2)


def scenario_arrays(data, reference, seed, scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown robustness scenario")
    train = reference["train"]
    removed = np.empty(0, dtype=train.dtype)
    edges = data["edges"].copy()
    synthetic = np.empty((0, 2), dtype=edges.dtype)
    if scenario.startswith("ratings_drop"):
        percent = int(scenario.removeprefix("ratings_drop"))
        count = len(train) * percent // 100
        order = deletion_order(data["pairs"], train, seed)
        if count > len(order):
            raise ValueError("Requested deletion conflicts with keeping one training pair per user")
        removed = np.sort(order[:count]).astype(train.dtype)
        train = np.setdiff1d(train, removed, assume_unique=True)
    else:
        percent = int(scenario.removeprefix("edges_add"))
        count = len(edges) * percent // 100
        # Prefixes of the same 30% draw make the 10% and 30% scenarios nested.
        additions = added_edge_order(edges, len(data["user_ids"]), len(edges)*30//100, seed)
        synthetic = additions[:count]
        edges = np.concatenate((edges, synthetic))
    users = len(data["user_ids"])
    items = len(data["item_ids"])
    pairs = data["pairs"][train]
    user_activity = np.bincount(pairs[:, 0], minlength=users).astype("<i4")
    item_count = np.bincount(pairs[:, 1], minlength=items).astype("<i4")
    from .data import groups
    active = user_activity > 0
    degree = np.bincount(edges[:, 0], minlength=users).astype("<i4")
    activity_group, _, _ = groups(user_activity, active)
    degree_group, _, _ = groups(degree, active)
    activity_group[~active] = degree_group[~active] = -1
    from pddsr_reproduction.data.prepare import training_statistics
    ratings = np.column_stack((data["pairs"], data["ratings"]))
    user_mean, item_mean, checked_users, checked_items, user_bias, item_bias = training_statistics(
        ratings, train, users, items)
    if not (np.array_equal(user_activity, checked_users) and np.array_equal(item_count, checked_items)):
        raise ValueError("Robustness training statistics disagree")
    result = dict(train=train, removed_train=removed, edges=edges, added_edges=synthetic,
                  user_activity=user_activity, item_count=item_count, original_out_degree=degree,
                  training_catalogue=np.flatnonzero(item_count).astype("<i4"),
                  evaluation_catalogue=reference["catalogue"].copy(),
                  training_activity_group=activity_group, training_degree_group=degree_group,
                  evaluation_activity_group=reference["activity_group"].copy(),
                  evaluation_degree_group=reference["degree_group"].copy(),
                  training_user_mean=user_mean, training_item_mean=item_mean,
                  training_user_bias=user_bias, training_item_bias=item_bias)
    for partition in ("validation", "test"):
        for name in (partition, f"{partition}_targets", f"{partition}_users"):
            result[name] = reference[name].copy()
    return result


def verify_scenario(data, reference, scenario, seed, actual):
    expected = scenario_arrays(data, reference, seed, scenario)
    if actual.keys() != expected.keys() or any(
            not np.array_equal(actual[name], value) for name, value in expected.items()):
        raise ValueError("Robustness scenario differs from its declared seeded transformation")
    original_active = reference["user_activity"] > 0
    if not (actual["user_activity"][original_active] >= 1).all():
        raise ValueError("Training-rating deletion emptied an original training user")
    if not np.array_equal(np.sort(np.r_[actual["train"], actual["removed_train"]]), reference["train"]):
        raise ValueError("Training rows are missing, duplicated or include held-out pairs")


def load_training_scenario(root, data, reference, common, split, seed, scenario):
    """Keep original evaluation cases while replacing training-only statistics."""
    from .data import read_arrays
    folder = root / "outputs/track_b/robustness_inputs" / f"seed_{seed}" / scenario
    prepared, metadata = read_arrays(folder)
    if (metadata["source_common_id"], metadata["source_split_id"], metadata["seed"], metadata["scenario"]) != (
            common["artifact_id"], split["artifact_id"], seed, scenario):
        raise ValueError("Robustness inputs belong to a different source split")
    verify_scenario(data, reference, scenario, seed, prepared)
    altered_data = dict(data, edges=prepared["edges"], original_out_degree=prepared["original_out_degree"])
    arrays = dict(reference)
    for name in ("train", "user_activity", "item_count", "original_out_degree"):
        arrays[name] = prepared[name]
    arrays["catalogue"] = prepared["evaluation_catalogue"]
    arrays["training_catalogue"] = prepared["training_catalogue"]
    arrays["activity_group"] = prepared["training_activity_group"]
    arrays["degree_group"] = prepared["training_degree_group"]
    arrays["evaluation_activity_group"] = prepared["evaluation_activity_group"]
    arrays["evaluation_degree_group"] = prepared["evaluation_degree_group"]
    binding = dict(scenario=scenario, artifact_id=metadata["artifact_id"],
                   training_pairs=len(prepared["train"]), removed_training_pairs=len(prepared["removed_train"]),
                   added_edges=len(prepared["added_edges"]),
                   training_catalogue_items=len(prepared["training_catalogue"]),
                   fixed_evaluation_catalogue_items=len(prepared["evaluation_catalogue"]))
    return altered_data, arrays, binding
