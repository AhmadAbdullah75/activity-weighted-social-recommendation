"""Validation-only timing and restart probe for the matched Ciao PDDSR."""
import argparse
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from pddsr_reproduction.data.prepare import training_statistics
from pddsr_reproduction.evaluation.candidates import known_sets
from pddsr_reproduction.evaluation.runner import representation_cache, score_cached
from pddsr_reproduction.models.pddsr import PDDSR, TrainingGraph
from pddsr_reproduction.training.runner import (
    graph_confidence, negative_samples, refresh, resolve_device, seed_all,
)
from pddsr_reproduction.utils.execution import apply_execution, configure_numerics, execution_settings
from pddsr_reproduction.utils.io import digest, identity, write_json

from .data import read_arrays, verify_partition
from .ranking import full_ranking
from .retention import VARIANTS, mask_edges, retention_summary
from pddsr_reproduction.models.components import smooth_confidence

KIND = "track_b_ciao_pddsr_profile_not_final"


def model_inputs(data, arrays, history_order):
    # Keep fractional ratings for statistics, and integer IDs for graph indexing.
    ratings = np.column_stack((data["pairs"], data["ratings"]))
    train = arrays["train"]
    users, items = len(data["user_ids"]), len(data["item_ids"])
    um, im, uc, ic, ub, ib = training_statistics(ratings, train, users, items)
    if not (np.array_equal(uc, arrays["user_activity"]) and np.array_equal(ic, arrays["item_count"])):
        raise ValueError("Train-only counts differ from prepared artifact")
    model_data = {k: data[k] for k in ("user_ids", "item_ids", "edges")}
    model_data.update(user_mean=um, item_mean=im, user_bias=ub, item_bias=ib)
    # TrainingGraph only uses the first two columns; never cast rating values to integers.
    graph_data = dict(model_data, ratings=np.column_stack((data["pairs"], np.zeros(len(ratings), dtype="<i4"))))
    return model_data, TrainingGraph(graph_data, {"train": train}, history_order)


def validation_users(arrays, seed, limit):
    users = arrays["validation_users"]
    if limit < 1:
        raise ValueError("Validation user limit must be positive")
    if len(users) <= limit:
        return users.copy()
    rng = np.random.default_rng(seed)
    groups = arrays["activity_group"][users]
    queues = [list(rng.permutation(users[groups == g])) for g in np.unique(groups)]
    selected = []
    while len(selected) < limit:
        for q in queues:
            if q and len(selected) < limit:
                selected.append(q.pop())
    return np.sort(np.asarray(selected, dtype="<i4"))


def rating_errors(actual, predicted, owners):
    actual, predicted, owners = map(np.asarray, (actual, predicted, owners))
    if (actual.ndim != 1 or predicted.shape != actual.shape or owners.shape != actual.shape or
            not len(actual) or not np.isfinite(actual).all() or not np.isfinite(predicted).all()):
        raise ValueError("Invalid rating error inputs")
    errors = actual.astype(np.float64) - predicted.astype(np.float64)
    _, idx = np.unique(owners, return_inverse=True)
    counts = np.bincount(idx)
    per_mae = np.bincount(idx, weights=np.abs(errors)) / counts
    per_mse = np.bincount(idx, weights=errors**2) / counts
    return dict(mae=float(np.abs(errors).mean()), rmse=float(np.sqrt(np.mean(errors**2))),
                user_macro_mae=float(per_mae.mean()), user_macro_rmse=float(np.sqrt(per_mse).mean()))


def validate(model, graph, data, arrays, users, settings):
    with torch.no_grad():
        cache = representation_cache(model, graph, settings["representation_batch"])
        def score(user, items):
            ids = model.tensor(items)
            us = model.tensor(np.full(len(items), user, dtype=np.int64))
            return model.score_representations(us, ids, cache[0][user].expand(len(items), -1),
                                               cache[1][ids]).cpu().numpy()
        report = full_ranking(data, arrays, "validation", score, chunk=settings["score_chunk"], users=users)
        rows = arrays["validation"]
        pairs = data["pairs"][rows]
        pred = score_cached(model, pairs[:, 0], pairs[:, 1], cache, settings["score_chunk"])
        report["ratings"] = rating_errors(data["ratings"][rows], pred, pairs[:, 0])
        report["rating_pairs"] = len(rows)
    return report


def code_identity(root):
    files = sorted(p for name in ("pddsr_track_b", "pddsr_reproduction")
                   for p in (root / "src" / name).rglob("*.py"))
    if not files:
        raise ValueError("Missing source files")
    return identity({p.relative_to(root).as_posix(): digest(p) for p in files})


def profile(root, output, *, seed, device_name, total_epochs, session_epochs, users_limit, resume=False,
            diagnostic_steps=None, variant="base", strength=0.5, floor=2, validation_every=1,
            after_epoch=None, graph_control=None, execution_context=None, robustness_scenario=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if min(total_epochs, session_epochs, validation_every) < 1:
        raise ValueError("Epoch budgets must be positive")
    if diagnostic_steps is not None and (device_name != "cpu" or diagnostic_steps < 1):
        raise ValueError("Partial epochs are allowed only for local CPU smoke tests")
    root_track = root / "outputs/track_b/ciao"
    data, common = read_arrays(root_track / "common")
    arrays, split = read_arrays(root_track / f"seed_{seed}")
    if split["common_id"] != common["artifact_id"] or split["seed"] != seed:
        raise ValueError("Wrong common or split artifact")
    verify_partition(data, arrays)
    robustness_binding = None
    if robustness_scenario is not None:
        from .robustness import load_training_scenario
        data, arrays, robustness_binding = load_training_scenario(
            root, data, arrays, common, split, seed, robustness_scenario)
    evaluation_arrays = dict(arrays)
    if robustness_scenario is not None:
        evaluation_arrays["activity_group"] = arrays["evaluation_activity_group"]
        evaluation_arrays["degree_group"] = arrays["evaluation_degree_group"]
    arrays["original_out_degree"] = data["original_out_degree"]
    config = yaml.safe_load((root / "configs/ciao.yaml").read_text())
    config.update(training_seed=seed, split_seed=seed)
    settings = execution_settings()
    configure_numerics()
    device = resolve_device(device_name)
    torch.set_num_threads(config["cpu_threads"])
    seed_all(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model_data, graph = model_inputs(data, arrays, config["history_order"])
    if graph_control is not None:
        from .controls import controlled_mask
        graph.set_retained(controlled_mask(graph.edges, graph.retained_mask, graph.n_users,
                                          graph_control, seed, 0))
    model = PDDSR(model_data, config).to(device)
    apply_execution(model, settings)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=0)
    rng = np.random.default_rng(seed)
    users = validation_users(arrays, seed, users_limit)
    binding = dict(kind=KIND, common_id=common["artifact_id"], split_id=split["artifact_id"],
                   source_id=code_identity(root), config=config, settings=settings,
                   validation_users=users.tolist(), total_epochs=total_epochs,
                   diagnostic_steps=diagnostic_steps, device=device_name,
                   python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                   gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                   variant=variant, strength=strength, floor=floor, validation_every=validation_every)
    if graph_control is not None:
        binding["graph_control"] = graph_control
    if execution_context is not None:
        binding["execution_context"] = execution_context
    if robustness_binding is not None:
        binding["robustness"] = robustness_binding
    checkpoint = output / "last.pt"
    output.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists() != resume:
        raise ValueError("Existing checkpoint: pass --resume; new run: choose an empty output directory")
    # Only load checkpoints created by this project in user-controlled storage.
    logs, start, initial_seconds = [], 1, None
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["binding"] != binding:
            raise ValueError("Profile resume configuration or environment changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        graph.set_retained(state["retained"])
        smooth = state["smooth"]
        rng.bit_generator.state = state["numpy_rng"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device=0)
        start = state["epoch"] + 1
        logs, initial_seconds = state["logs"], state["initial_graph_seconds"]
    else:
        t = time.perf_counter()
        smooth = graph_confidence(model, graph, settings["confidence_batch"])
        initial_seconds = time.perf_counter() - t
    known = known_sets(graph.train, graph.n_users)
    social_exclusion = [set([u]) for u in range(graph.n_users)]
    for u, v in graph.edges:
        social_exclusion[u].add(int(v))
    user_universe = np.arange(graph.n_users)
    for epoch in range(start, min(total_epochs + 1, start + session_epochs)):
        t = time.perf_counter()
        model.train()
        permutation = rng.permutation(len(graph.train))
        loss_sum, steps = 0., 0
        for offset in range(0, len(permutation), config["batch_size"]):
            batch = graph.train[permutation[offset:offset + config["batch_size"]]]
            u, i = batch[:, 0], batch[:, 1]
            j = negative_samples(rng, u, arrays.get("training_catalogue", arrays["catalogue"]), known)
            edge = graph.edges[rng.integers(len(graph.edges), size=len(batch))]
            other = negative_samples(rng, edge[:, 0], user_universe, social_exclusion)
            optimizer.zero_grad(set_to_none=True)
            scores = model.score(np.r_[u, u], np.r_[i, j], graph)
            q = model.confidence(np.r_[edge, np.column_stack((edge[:, 0], other))],
                                 graph, model.item_embedding)
            n = len(batch)
            bpr = F.softplus(-(scores[:n] - scores[n:])).sum()
            bce = F.softplus(-q[:n]).sum() + F.softplus(q[n:]).sum()
            loss = config["alpha"] * bce + (1 - config["alpha"]) * bpr
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite profile loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Nonfinite gradient")
            optimizer.step()
            loss_sum += float(loss.detach())
            steps += 1
            if diagnostic_steps is not None and steps >= diagnostic_steps:
                break
        if device.type == "cuda":
            torch.cuda.synchronize()
        log = dict(epoch=epoch, steps=steps, loss_sum=loss_sum, train_seconds=time.perf_counter()-t)
        if epoch % config["refresh_interval"] == 0:
            t = time.perf_counter()
            before = graph.retained_mask.copy()
            if variant == "base":
                smooth, _ = refresh(model, graph, smooth, config, settings)
            else:
                current = graph_confidence(model, graph, settings["confidence_batch"])
                smooth = smooth_confidence(smooth, current, config["beta"])
                keep, _ = mask_edges(graph.edges, smooth.numpy(), arrays, config, variant, strength, floor)
                graph.set_retained(keep)
            if graph_control is not None:
                graph.set_retained(controlled_mask(graph.edges, graph.retained_mask, graph.n_users,
                                                  graph_control, seed, epoch))
            log["refresh"] = retention_summary(before, graph.retained_mask, graph.edges, smooth.numpy(), arrays)
            log["refresh_seconds"] = time.perf_counter() - t
        report = None
        if epoch % validation_every == 0 or epoch == total_epochs:
            t = time.perf_counter()
            report = validate(model, graph, data, evaluation_arrays, users, settings)
            log.update(validation_seconds=time.perf_counter() - t, validation=report["metrics"],
                       rating_validation=report["ratings"], rating_pairs=report["rating_pairs"],
                       validation_candidates=sum(r["candidates"] for r in report["per_user"]))
        log.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                   cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if device.type == "cuda" else None)
        logs.append(log)
        temp = checkpoint.with_suffix(".writing")
        torch.save(dict(binding=binding, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        retained=graph.retained_mask, smooth=smooth, logs=logs, initial_graph_seconds=initial_seconds,
                        numpy_rng=rng.bit_generator.state, python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(0) if device.type == "cuda" else None), temp)
        os.replace(temp, checkpoint)
        write_json(output / "profile.json", dict(
            binding=binding, kind=KIND, device=device_name, resumed_after=start-1 if resume else None,
            completed_profile_epochs=len(logs), target_profile_epochs=total_epochs,
            status="profile_finished" if len(logs) == total_epochs else "profile_paused",
            validation_partition="validation", eligible_validation_users=len(arrays["validation_users"]),
            profiled_validation_users=len(users), initial_graph_seconds=initial_seconds,
            epochs=logs, checkpoint_sha256=digest(checkpoint)))
        print(json.dumps(log), flush=True)
        if after_epoch is not None and after_epoch(checkpoint, logs, report):
            break
    summary = dict(binding=binding, kind=KIND, device=device_name, resumed_after=start-1 if resume else None,
                   completed_profile_epochs=len(logs), target_profile_epochs=total_epochs,
                   status="profile_finished" if len(logs) == total_epochs else "profile_paused",
                   validation_partition="validation", eligible_validation_users=len(arrays["validation_users"]),
                   profiled_validation_users=len(users), initial_graph_seconds=initial_seconds,
                   epochs=logs, checkpoint_sha256=digest(checkpoint))
    write_json(output / "profile.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--session-epochs", type=int, default=1)
    parser.add_argument("--validation-users", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnostic-steps", type=int)
    parser.add_argument("--variant", choices=VARIANTS, default="base")
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--floor", type=int, default=2)
    parser.add_argument("--validation-every", type=int, default=1)
    args = parser.parse_args()
    result = profile(args.root, args.output, seed=args.seed, device_name=args.device,
                     total_epochs=args.epochs, session_epochs=args.session_epochs,
                     users_limit=args.validation_users, resume=args.resume,
                     diagnostic_steps=args.diagnostic_steps, variant=args.variant,
                     strength=args.strength, floor=args.floor, validation_every=args.validation_every)
    print(result["status"], "epochs:", result["completed_profile_epochs"], flush=True)
