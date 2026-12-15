"""Validation-only graph interventions on frozen selected PDDSR checkpoints."""
import argparse
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from pddsr_reproduction.models.pddsr import PDDSR
from pddsr_reproduction.utils.execution import apply_execution, configure_numerics
from pddsr_reproduction.utils.io import array_digest, digest, write_json
from pddsr_track_b.data import read_arrays, verify_partition
from pddsr_track_b.profile import model_inputs, validate

CONDITIONS = ("selected", "no_social", "original_graph", "random_per_user", "random_total")


def intervention_mask(edges, selected, users, condition, seed):
    edges, selected = np.asarray(edges), np.asarray(selected)
    if (edges.ndim != 2 or edges.shape[1] != 2 or selected.dtype != np.bool_ or
            selected.shape != (len(edges),) or condition not in CONDITIONS or
            users < 1 or (len(edges) and (edges.min() < 0 or edges.max() >= users))):
        raise ValueError("Invalid graph intervention")
    if condition == "selected":
        return selected.copy()
    if condition == "no_social":
        return np.zeros(len(edges), dtype=bool)
    if condition == "original_graph":
        return np.ones(len(edges), dtype=bool)
    rng = np.random.default_rng(seed)
    random_priority = rng.random(len(edges))
    if condition == "random_total":
        keep = np.zeros(len(edges), dtype=bool)
        order = np.lexsort((edges[:, 1], edges[:, 0], random_priority))
        keep[order[:int(selected.sum())]] = True
        return keep
    counts = np.bincount(edges[selected, 0], minlength=users)
    degree = np.bincount(edges[:, 0], minlength=users)
    order = np.lexsort((edges[:, 1], random_priority, edges[:, 0]))
    starts = np.cumsum(degree) - degree
    rank = np.arange(len(order)) - starts[edges[order, 0]]
    keep = np.zeros(len(edges), dtype=bool)
    keep[order] = rank < counts[edges[order, 0]]
    return keep


@torch.no_grad()
def evaluate(root, key, condition, output, device_name, diagnostic_users=None):
    if condition not in CONDITIONS or (diagnostic_users is not None and
                                       (device_name != "cpu" or diagnostic_users < 1)):
        raise ValueError("Subsets are limited to local CPU diagnostics")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    configure_numerics()
    torch.set_num_threads(4)
    device = torch.device(device_name)
    manifest = json.loads((root / "graph_controls_manifest.json").read_text())
    spec = manifest["checkpoints"][key]
    checkpoint = root / spec["path"]
    if digest(checkpoint) != manifest["files"][spec["path"]]:
        raise ValueError("Selected checkpoint hash mismatch")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    binding = state["binding"]
    data, common = read_arrays(root / "outputs/track_b/ciao/common")
    arrays, split = read_arrays(root / f"outputs/track_b/ciao/seed_{spec['seed']}")
    verify_partition(data, arrays)
    if (binding["common_id"], binding["split_id"], state["epoch"]) != (
            common["artifact_id"], split["artifact_id"], spec["selected_epoch"]):
        raise ValueError("Frozen checkpoint and inputs differ")
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
            raise RuntimeError("Choose Tesla T4 for this validation audit")
        expected = ("3.12.13", "2.11.0+cu128", "2.0.2")
        if (platform.python_version(), str(torch.__version__), np.__version__) != expected:
            raise RuntimeError("Use the original Python/PyTorch/NumPy environment")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    features, graph = model_inputs(data, arrays, binding["config"]["history_order"])
    mask_seed = spec["seed"] + 110000
    keep = intervention_mask(data["edges"], state["retained"], len(data["user_ids"]), condition, mask_seed)
    graph.set_retained(keep)
    model = PDDSR(features, binding["config"]).to(device)
    model.load_state_dict(state["model"], strict=True)
    apply_execution(model, binding["settings"])
    model.eval()
    users = arrays["validation_users"]
    if diagnostic_users is not None:
        users = users[:diagnostic_users]
    result = validate(model, graph, data, arrays, users, binding["settings"])
    selected = json.loads((root / spec["validation_path"]).read_text())
    comparison = None
    if condition == "selected" and diagnostic_users is None:
        differences = {name: float(value-selected["metrics"][name])
                       for name, value in result["metrics"].items()}
        comparison = dict(differences=differences,
                          maximum_absolute_metric_difference=max(abs(value) for value in differences.values()),
                          note="Strict inference may change floating-point ties; differences are reported without selecting a replacement checkpoint.")
    if device.type == "cuda":
        torch.cuda.synchronize()
    kept_degree = np.bincount(data["edges"][keep, 0], minlength=len(data["user_ids"]))
    selected_degree = np.bincount(data["edges"][state["retained"], 0], minlength=len(data["user_ids"]))
    report = dict(key=key, condition=condition, seed=spec["seed"], variant=spec["variant"],
                  audit_id=manifest["audit_id"], partition="validation", diagnostic=diagnostic_users is not None,
                  selected_epoch=state["epoch"], checkpoint_sha256=digest(checkpoint),
                  common_id=common["artifact_id"], split_id=split["artifact_id"],
                  graph=dict(original_edges=len(data["edges"]), selected_edges=int(state["retained"].sum()),
                             retained_edges=int(keep.sum()), mask_sha256=array_digest(keep), random_seed=mask_seed,
                             same_total_budget=bool(keep.sum()==state["retained"].sum()),
                             same_outgoing_budgets=bool(np.array_equal(kept_degree, selected_degree))),
                  validation=result, selected_validation_comparison=comparison,
                  seconds=time.perf_counter()-started, device=device_name,
                  gpu=torch.cuda.get_device_name(0) if device.type=="cuda" else None,
                  python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                  deterministic_algorithms=True, cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                  peak_allocated=torch.cuda.max_memory_allocated() if device.type=="cuda" else None,
                  peak_reserved=torch.cuda.max_memory_reserved() if device.type=="cuda" else None,
                  inference_only=True, retrained=False, test_scored=False)
    write_json(output, report)
    print(key, condition, len(users), result["metrics"]["ndcg@20"], f"{report['seconds']:.1f}s", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--diagnostic-users", type=int)
    args = parser.parse_args()
    evaluate(Path.cwd(), args.key, args.condition, args.output, args.device, args.diagnostic_users)
