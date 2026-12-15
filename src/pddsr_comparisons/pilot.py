"""Resumable full-validation timing run on the matched Ciao split."""
import argparse
import math
import os
from pathlib import Path
import platform
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from pddsr_reproduction.evaluation.candidates import known_sets
from pddsr_reproduction.training.runner import negative_samples, resolve_device, seed_all
from pddsr_reproduction.utils.execution import configure_numerics
from pddsr_reproduction.utils.io import digest, identity, write_json
from pddsr_track_b.data import SEEDS, read_arrays, verify_partition
from pddsr_track_b.profile import code_identity, rating_errors
from pddsr_track_b.ranking import full_ranking

from .diffnetpp import DiffNetPlusPlus
from .graphrec import GraphRec
from .lightgcn import LightGCN
from .neumf import NeuMF
from .rating_mf import RatingMF
from .svdpp import SVDPlusPlus
from .trustmf import TrustMF

SETTINGS = {
    "svdpp": dict(dimension=8, batch_size=1024, learning_rate=.005, weight_decay=.02, score_chunk=4096),
    "rating_mf": dict(dimension=8, batch_size=1024, learning_rate=.005, weight_decay=.02, score_chunk=4096),
    "neumf": dict(dimension=8, batch_size=1024, learning_rate=.001, negatives=4, score_chunk=4096),
    "lightgcn": dict(dimension=8, layers=3, batch_size=2048, learning_rate=.001, negatives=1,
                     regularization=.0001, score_chunk=4096),
    "trustmf": dict(dimension=8, batch_size=1024, learning_rate=.01, trust_weight=1.,
                    regularization=.001, max_rating=5., score_chunk=4096),
    "graphrec": dict(dimension=8, batch_size=512, learning_rate=.001, dropout=.2, score_chunk=4096),
    "diffnetpp": dict(dimension=8, layers=2, batch_size=8192, learning_rate=.001, negatives=1,
                      rating_above=3., regularization=.0001, score_chunk=4096),
}


@torch.no_grad()
def evaluate(model, data, arrays, device, settings, users=None):
    model.eval()
    predicts_ratings = isinstance(model, (SVDPlusPlus, RatingMF, TrustMF, GraphRec))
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
        if isinstance(model, SVDPlusPlus):
            pred = model.score(owners, items, vectors[owners])
        elif isinstance(model, (LightGCN, DiffNetPlusPlus)):
            pred = model.score(owners, items, graph_vectors)
        elif isinstance(model, GraphRec):
            pred = model.score(user_vectors[owners], item_vectors[items])
        else:
            pred = model(owners, items)
        return pred.cpu().numpy()

    def rank_score(user, item_ids):
        items = torch.as_tensor(item_ids, device=device, dtype=torch.long)
        return score(torch.full_like(items, user), items)

    chunk = settings["score_chunk"]
    report = full_ranking(data, arrays, "validation", rank_score, chunk=chunk, users=users)
    if not predicts_ratings:
        return report
    val = arrays["validation"]
    pairs = torch.as_tensor(data["pairs"][val], device=device, dtype=torch.long)
    pred = np.concatenate([score(rows[:, 0], rows[:, 1]) for rows in pairs.split(chunk)])
    report["ratings"] = rating_errors(data["ratings"][val], pred, data["pairs"][val, 0])
    report["rating_pairs"] = len(val)
    return report


def save_state(path, state):
    temporary = path.with_suffix(".writing")
    torch.save(state, temporary)
    os.replace(temporary, path)


def run(root, output, seed, device_name, target, cap=3, *, method="svdpp", diagnostic=False,
        validation_every=1, patience=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if seed not in SEEDS or not 1 <= target <= cap or (diagnostic and device_name != "cpu"):
        raise ValueError("Expected a known Ciao seed and a valid epoch target. CPU only for diagnostics.")
    if validation_every < 1 or (patience is not None and patience < 1):
        raise ValueError("Validation cadence and patience must be positive")
    inputs = root / "outputs/track_b/ciao"
    data, common = read_arrays(inputs / "common")
    arrays, split = read_arrays(inputs / f"seed_{seed}")
    if split["seed"] != seed or split["common_id"] != common["artifact_id"]:
        raise ValueError("Invalid split binding")
    verify_partition(data, arrays)
    device = resolve_device(device_name)
    torch.set_num_threads(4)
    configure_numerics()
    seed_all(seed)
    source = {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name(f"{method}.py"))}
    settings = SETTINGS[method]
    binding = dict(method=method, split_seed=seed, training_seed=seed, epoch_cap=cap,
                   data=common["artifact_id"], split=split["artifact_id"], code=identity(source),
                   shared_source=code_identity(root), settings=settings,
                   device=device_name, gpu=torch.cuda.get_device_name(0) if device_name == "cuda" else None,
                   python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                   diagnostic=diagnostic, selection="validation full-catalogue user-macro ndcg@20; ties keep earlier")
    final_schedule = patience is not None
    if final_schedule:
        binding.update(validation_every=validation_every, patience=patience, phase="final_training")
    train = arrays["train"]
    all_train_pairs = data["pairs"][train]
    if method == "diffnetpp":
        train = train[data["ratings"][train] > settings["rating_above"]]
        if not len(train):
            raise ValueError("DiffNet++ has no positive training pairs after rating binarization")
    train_pairs = data["pairs"][train]
    pairs = torch.as_tensor(train_pairs, device=device, dtype=torch.long)
    if method in ("svdpp", "rating_mf"):
        constructor = SVDPlusPlus if method == "svdpp" else RatingMF
        model = constructor(data, arrays, settings["dimension"]).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning_rate"],
                                    weight_decay=settings["weight_decay"])
        ratings = torch.as_tensor(data["ratings"][train], device=device, dtype=torch.float32)
    elif method == "trustmf":
        model = TrustMF(len(data["user_ids"]), len(data["item_ids"]), settings["dimension"],
                        settings["max_rating"]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        ratings = torch.as_tensor(data["ratings"][train], device=device, dtype=torch.float32)
        edges = torch.as_tensor(data["edges"], device=device, dtype=torch.long)
        # Items without a rating in training have no fitted item factors in either branch.
        with torch.no_grad():
            cold = torch.as_tensor(arrays["item_count"] == 0, device=device)
            model.items[:, cold] = 0.
    elif method == "graphrec":
        model = GraphRec(len(data["user_ids"]), len(data["item_ids"]), train_pairs, data["ratings"][train],
                         data["edges"], settings["dimension"], settings["dropout"]).to(device)
        optimizer = torch.optim.RMSprop(model.parameters(), lr=settings["learning_rate"])
        ratings = torch.as_tensor(data["ratings"][train], device=device, dtype=torch.float32)
    else:
        users, items = len(data["user_ids"]), len(data["item_ids"])
        if method == "lightgcn":
            model = LightGCN(users, items, train_pairs, settings["dimension"], settings["layers"]).to(device)
        elif method == "diffnetpp":
            model = DiffNetPlusPlus(users, items, train_pairs, data["edges"], settings["dimension"],
                                   settings["layers"]).to(device)
        else:
            model = NeuMF(users, items, settings["dimension"]).to(device)
        decay = 2 * settings["regularization"] if method == "diffnetpp" else 0.
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"], weight_decay=decay)
        exclusions = known_sets(all_train_pairs, users)
    output.mkdir(parents=True, exist_ok=True)
    last = output / "last.pt"
    logs = []
    best = None
    stale = 0
    if last.exists():
        # Read only checkpoints produced by this runner or restored from your own backup.
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["binding"] != binding or state["epoch"] > target:
            raise ValueError("Checkpoint binding or target differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        logs, best = state["logs"], state["best"]
        stale = state.get("stale", 0)

    for epoch in range(len(logs) + 1, target + 1):
        if final_schedule and stale >= patience:
            break
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        # Epoch-derived permutation is independent of restart points.
        rng = np.random.default_rng([seed, epoch])
        if method == "graphrec":
            torch.manual_seed(int(rng.integers(2**32)))
        order = rng.permutation(len(train))
        if diagnostic:
            order = order[:settings["batch_size"]]
        negatives_per_pair = settings.get("negatives", 0)
        if negatives_per_pair:
            owners = np.repeat(train_pairs[order, 0], negatives_per_pair)
            negatives = negative_samples(rng, owners, arrays["catalogue"], exclusions)
            batch_negatives = torch.as_tensor(negatives.reshape(len(order), negatives_per_pair), device=device)
        total_error = 0.0
        batches = torch.as_tensor(order, device=device).split(settings["batch_size"])
        if method == "trustmf":
            trust_order = rng.permutation(len(edges))
            if diagnostic:
                trust_order = trust_order[:settings["batch_size"]]
            trust_batches = torch.as_tensor(trust_order, device=device).tensor_split(len(batches))
        for offset, batch in enumerate(batches):
            users, items = pairs[batch].unbind(1)
            if negatives_per_pair:
                start = offset * settings["batch_size"]
                sampled = batch_negatives[start:start + len(batch)].reshape(-1)
                if method == "lightgcn":
                    error = loss = model.bpr(users, items, sampled, settings["regularization"])
                elif method == "diffnetpp":
                    error = loss = model.bpr(users, items, sampled)
                else:
                    logits = model(torch.cat((users, users.repeat_interleave(negatives_per_pair))),
                                   torch.cat((items, sampled)))
                    labels = (torch.arange(len(logits), device=device) < len(batch)).to(logits.dtype)
                    error = loss = F.binary_cross_entropy_with_logits(logits, labels)
            elif method == "trustmf":
                trusters, trustees = edges[trust_batches[offset]].unbind(1)
                loss = model.loss(users, items, ratings[batch], trusters, trustees,
                                  settings["trust_weight"], settings["regularization"])
                with torch.no_grad():
                    error = (model(users, items) - ratings[batch]).square().mean()
            else:
                error = (model(users, items) - ratings[batch]).square().mean()
                loss = error * .5
            optimizer.zero_grad(set_to_none=True)
            if final_schedule and not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {method} loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_error += float(error.detach()) * len(batch)
        train_seconds = time.perf_counter() - started
        report = dict(epoch=epoch, examples=len(order), training_seconds=train_seconds)
        if negatives_per_pair:
            key = {"lightgcn": "train_regularized_bpr", "diffnetpp": "train_bpr"}.get(method, "train_bce")
            report[key] = total_error / len(order)
            report["sampled_negatives"] = len(order) * negatives_per_pair
        else:
            report["train_rmse"] = math.sqrt(total_error / len(order))
            if method == "trustmf":
                report["trust_edges"] = len(trust_order)
        if epoch % validation_every == 0 or epoch == cap:
            started = time.perf_counter()
            val = evaluate(model, data, arrays, device, settings, users=arrays["validation_users"][:8] if diagnostic else None)
            report.update(validation_seconds=time.perf_counter() - started, validation=val["metrics"],
                          validation_users=val["evaluated_users"], eligible_users=val["eligible_users"])
            if "ratings" in val:
                report.update(ratings=val["ratings"], rating_pairs=val["rating_pairs"])
            primary = report["validation"]["ndcg@20"]
            if best is None or primary > best["ndcg20"]:
                best = dict(epoch=epoch, ndcg20=primary, model={k: v.detach().cpu().clone()
                             for k, v in model.state_dict().items()}, validation=val)
                stale = 0
            else:
                stale += 1
        report.update(cuda_peak_allocated=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                      cuda_peak_reserved=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None)
        logs.append(report)
        save_state(last, dict(binding=binding, epoch=epoch, model=model.state_dict(),
                             optimizer=optimizer.state_dict(), logs=logs, best=best, stale=stale))
        print(report, flush=True)

    completed = len(logs)
    status = "pilot_finished" if completed == cap else "pilot_paused"
    if final_schedule:
        status = "completed" if completed == cap or stale >= patience else "paused"
    report = dict(binding=binding, status=status, completed_epochs=completed,
                  selected_epoch=best["epoch"] if best else None, selected_ndcg20=best["ndcg20"] if best else None,
                  checkpoint_sha256=digest(last), epochs=logs)
    if final_schedule and any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError(f"Nonfinite {method} parameters at epoch {completed}")
    if final_schedule:
        report["stop_reason"] = "epoch_cap" if completed == cap else "patience" if stale >= patience else None
    write_json(output / "report.json", report)
    write_json(output / "selected_validation.json", best["validation"] if best else None)
    archive = (output / "training_backup.zip" if final_schedule else
               output.parent / f"track_b_{method}_seed{seed}_epoch{target}.zip")
    temporary = archive.with_suffix(".writing")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
        for name in ("last.pt", "report.json", "selected_validation.json"):
            z.write(output / name, name)
    os.replace(temporary, archive)
    print("Saved", archive, "SHA256", digest(archive), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--method", choices=SETTINGS, default="svdpp")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--cap", type=int, default=3)
    parser.add_argument("--validation-every", type=int, default=1)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--diagnostic", action="store_true")
    options = parser.parse_args()
    run(Path.cwd(), options.output, options.seed, options.device, options.target, options.cap,
        method=options.method, diagnostic=options.diagnostic,
        validation_every=options.validation_every, patience=options.patience)
