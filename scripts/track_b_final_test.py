"""Evaluate frozen validation-selected Ciao checkpoints without training."""
import argparse
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from pddsr_reproduction.evaluation.runner import representation_cache, score_cached
from pddsr_reproduction.models.pddsr import PDDSR
from pddsr_reproduction.utils.execution import apply_execution, configure_numerics
from pddsr_reproduction.utils.io import digest, write_json
from pddsr_track_b.data import read_arrays, verify_partition
from pddsr_track_b.profile import model_inputs, rating_errors
from pddsr_track_b.ranking import full_ranking, sampled_candidates, top_items, user_metrics
from pddsr_comparisons.svdpp import SVDPlusPlus
from pddsr_comparisons.rating_mf import RatingMF
from pddsr_comparisons.neumf import NeuMF
from pddsr_comparisons.lightgcn import LightGCN
from pddsr_comparisons.trustmf import TrustMF
from pddsr_comparisons.graphrec import GraphRec
from pddsr_comparisons.diffnetpp import DiffNetPlusPlus


def cached_candidates(data, arrays, partition, seed, count, folder, evaluation_id, split_id):
    """Reuse exactly the shared sampler's arrays across models in this session."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{partition}_{seed}_{count}.npz"
    metadata = path.with_suffix(".json")
    binding = dict(evaluation_id=evaluation_id, split_id=split_id, seed=seed,
                   partition=partition, negatives=count)
    if metadata.is_file() and path.is_file():
        saved = json.loads(metadata.read_text())
        if saved["binding"] != binding or saved["sha256"] != digest(path):
            raise ValueError("Cached candidate identity or content changed")
        with np.load(path, allow_pickle=False) as bundle:
            return {key: bundle[key] for key in bundle.files}
    result = sampled_candidates(data, arrays, partition, seed, count)
    pending = path.with_suffix(".partial")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, **result)
    pending.replace(path)
    write_json(metadata, dict(binding=binding, sha256=digest(path)))
    return result


def make_model(method, data, arrays, binding, device):
    settings = binding["settings"]
    if method in ("base", "full", "activity_only", "floor_only"):
        features, graph = model_inputs(data, arrays, binding["config"]["history_order"])
        model = PDDSR(features, binding["config"]).to(device)
        apply_execution(model, settings)
        return model, graph
    users, items = len(data["user_ids"]), len(data["item_ids"])
    pairs = data["pairs"][arrays["train"]]
    ratings = data["ratings"][arrays["train"]]
    dimension = settings["dimension"]
    if method in ("svdpp", "rating_mf"):
        constructor = SVDPlusPlus if method == "svdpp" else RatingMF
        model = constructor(data, arrays, dimension)
    elif method == "neumf":
        model = NeuMF(users, items, dimension)
    elif method == "lightgcn":
        model = LightGCN(users, items, pairs, dimension, settings["layers"])
    elif method == "trustmf":
        model = TrustMF(users, items, dimension, settings["max_rating"])
    elif method == "graphrec":
        model = GraphRec(users, items, pairs, ratings, data["edges"], dimension, settings["dropout"])
    elif method == "diffnetpp":
        model = DiffNetPlusPlus(users, items, pairs[ratings > settings["rating_above"]],
                               data["edges"], dimension, settings["layers"])
    else:
        raise ValueError(f"Unknown method: {method}")
    return model.to(device), None


def scoring(model, graph, state, data, settings, device):
    if graph is not None:
        graph.set_retained(state["retained"])
        cache = representation_cache(model, graph, settings["representation_batch"])

        def score(owners, items):
            return score_cached(model, owners, items, cache, settings["score_chunk"])
        return score
    if isinstance(model, SVDPlusPlus):
        vectors = torch.cat([model.user_vectors(batch) for batch in
                             torch.arange(len(data["user_ids"]), device=device).split(256)])
    elif isinstance(model, (LightGCN, DiffNetPlusPlus)):
        graph_vectors = model.propagate()
    elif isinstance(model, GraphRec):
        user_vectors = torch.cat([model.user_vectors(batch) for batch in
                                  torch.arange(len(data["user_ids"]), device=device).split(256)])
        item_vectors = torch.cat([model.item_vectors(batch) for batch in
                                  torch.arange(len(data["item_ids"]), device=device).split(1024)])

    def score(owners, items):
        owners = torch.as_tensor(owners, device=device, dtype=torch.long)
        items = torch.as_tensor(items, device=device, dtype=torch.long)
        if isinstance(model, SVDPlusPlus):
            result = model.score(owners, items, vectors[owners])
        elif isinstance(model, (LightGCN, DiffNetPlusPlus)):
            result = model.score(owners, items, graph_vectors)
        elif isinstance(model, GraphRec):
            result = model.score(user_vectors[owners], item_vectors[items])
        else:
            result = model(owners, items)
        return result.cpu().numpy()
    return score


@torch.no_grad()
def evaluate(root, key, output, device_name, partition="test", limit=None):
    if partition not in ("validation", "test") or (limit is not None and (partition == "test" or limit < 1)):
        raise ValueError("Diagnostic subsets are permitted only on validation.")
    manifest = json.loads((root / "final_test_manifest.json").read_text())
    spec = manifest["checkpoints"][key]
    checkpoint = root / spec["path"]
    if digest(checkpoint) != manifest["files"][spec["path"]]:
        raise ValueError("Selected checkpoint hash mismatch")
    # Trusted user-produced checkpoints have been verified before packaging.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    binding = state["binding"]
    seed, method = spec["seed"], spec["method"]
    source = root / "outputs/track_b/ciao"
    data, common = read_arrays(source / "common")
    arrays, split = read_arrays(source / f"seed_{seed}")
    verify_partition(data, arrays)
    if split["common_id"] != common["artifact_id"] or split["seed"] != seed:
        raise ValueError("Prepared split identity mismatch")
    ids = ((binding["common_id"], binding["split_id"]) if method in
           ("base", "full", "activity_only", "floor_only") else (binding["data"], binding["split"]))
    if ids != (common["artifact_id"], split["artifact_id"]) or state["epoch"] != spec["selected_epoch"]:
        raise ValueError("Checkpoint differs from frozen data or selected epoch")
    configure_numerics()
    torch.set_num_threads(4)
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    model, graph = make_model(method, data, arrays, binding, device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    score = scoring(model, graph, state, data, binding["settings"], device)

    def rank_score(user, items):
        return score(np.full(len(items), user, dtype=np.int64), items)

    users = None if limit is None else arrays[f"{partition}_users"][:limit]
    result = full_ranking(data, arrays, partition, rank_score,
                          chunk=binding["settings"]["score_chunk"], users=users, include_ranked=True)
    sampled = {}
    eligible = arrays[f"{partition}_users"]
    allowed = set(eligible if users is None else users)
    targets = data["pairs"][arrays[f"{partition}_targets"]]
    for count in (99, 1000):
        candidates = cached_candidates(data, arrays, partition, seed, count,
                                       output.parent / "candidate_cache", manifest["evaluation_id"],
                                       split["artifact_id"])
        rows = []
        for index, user in enumerate(candidates["users"]):
            if user not in allowed:
                continue
            items = candidates["items"][candidates["offsets"][index]:candidates["offsets"][index+1]]
            lo, hi = np.searchsorted(targets[:, 0], [user, user+1])
            relevant = targets[lo:hi, 1]
            ranked = top_items(int(user), items, rank_score, chunk=binding["settings"]["score_chunk"])
            rows.append(dict(user=int(user), candidates=len(items), targets=len(relevant),
                             ranked_items=ranked.tolist(),
                             **user_metrics(ranked, relevant)))
        sampled[str(count)] = dict(negative_budget=count, candidate_seed=seed,
                                   metrics={k: float(np.mean([r[k] for r in rows]))
                                            for k in rows[0] if "@" in k}, per_user=rows)
    ratings = None
    if graph is not None or isinstance(model, (SVDPlusPlus, RatingMF, TrustMF, GraphRec)):
        rows = arrays[partition]
        pairs = data["pairs"][rows]
        predictions = np.concatenate([score(batch[:, 0], batch[:, 1]) for batch in
                                      np.array_split(pairs, max(1, (len(pairs)+4095)//4096))])
        ratings = dict(pairs=len(rows), **rating_errors(data["ratings"][rows], predictions, pairs[:, 0]))
        owners, inverse = np.unique(pairs[:, 0], return_inverse=True)
        counts = np.bincount(inverse)
        errors = data["ratings"][rows].astype(np.float64) - predictions.astype(np.float64)
        mae = np.bincount(inverse, weights=np.abs(errors)) / counts
        rmse = np.sqrt(np.bincount(inverse, weights=errors**2) / counts)
        ratings["per_user"] = [dict(user=int(user), pairs=int(counts[index]),
                                    mae=float(mae[index]), rmse=float(rmse[index]),
                                    activity_group=int(arrays["activity_group"][user]),
                                    degree_group=int(arrays["degree_group"][user]))
                               for index, user in enumerate(owners)]
    if device.type == "cuda":
        torch.cuda.synchronize()
    report = dict(key=key, seed=seed, method=method, selected_epoch=state["epoch"],
                  checkpoint_sha256=digest(checkpoint), evaluation_id=manifest["evaluation_id"],
                  common_id=common["artifact_id"], split_id=split["artifact_id"],
                  partition=partition, diagnostic=limit is not None,
                  full_ranking=result, sampled_ranking=sampled, ratings=ratings,
                  wall_seconds=time.perf_counter()-started, python=platform.python_version(),
                  torch=str(torch.__version__), numpy=np.__version__, device=device_name,
                  gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                  peak_allocated=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                  peak_reserved=torch.cuda.max_memory_reserved() if device.type == "cuda" else None)
    write_json(output, report)
    print(key, partition, result["evaluated_users"], result["metrics"]["ndcg@20"],
          f"{report['wall_seconds']:.1f}s", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--partition", choices=("validation", "test"), default="test")
    parser.add_argument("--validation-users", type=int)
    args = parser.parse_args()
    evaluate(Path.cwd(), args.key, args.output, args.device, args.partition, args.validation_users)
