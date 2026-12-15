"""Bounded, resumable revision pilot. Training/validation only; never test.

CPU diagnosis example: python -m pddsr_revision.pilot --arm gated_positive
  --device cpu --epochs 1 --diagnostic-steps 2 --output SOME_NEW_FOLDER
Real pilot arms are fixed in the research plan; no performance is implied here.
"""
import argparse
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from pddsr_comparisons.lightgcn import LightGCN
from pddsr_reproduction.evaluation.candidates import known_sets
from pddsr_reproduction.training.runner import negative_samples, seed_all
from pddsr_reproduction.utils.execution import configure_numerics
from pddsr_reproduction.utils.io import digest, identity, write_json
from pddsr_track_b.data import read_arrays
from pddsr_track_b.ranking import full_ranking
from .model import ActivityGatedSocialResidual

ARMS = ("lightgcn_all", "lightgcn_positive", "gated_positive")
SETTINGS = dict(dimension=8, layers=3, batch_size=2048, learning_rate=.001,
                regularization=.0001, score_chunk=4096, gate_cap=.25, epoch_cap=5,
                validation_every=5, seed=42, positive_threshold=4.)


@torch.no_grad()
def evaluate_validation(model, data, arrays, device):
    model.eval()
    vectors = model.propagate()
    def score(user, items):
        item_ids = torch.as_tensor(items, device=device, dtype=torch.long)
        owners = torch.full_like(item_ids, user)
        return model.score(owners, item_ids, vectors).cpu().numpy()
    return full_ranking(data, arrays, 'validation', score,
                        chunk=SETTINGS['score_chunk'], include_ranked=True)


def positive_rows(data, arrays, arm):
    if arm not in ARMS:
        raise ValueError("Unknown revision arm")
    train = arrays["train"]
    if arm != "lightgcn_all":
        train = train[data["ratings"][train] >= SETTINGS["positive_threshold"]]
    if not len(train):
        raise ValueError("No positive training rows")
    return train


def run(root, output, *, arm, device_name="cpu", epochs=5, diagnostic_steps=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if arm not in ARMS or not 1 <= epochs <= SETTINGS["epoch_cap"]:
        raise ValueError("Use a declared arm and pilot epoch budget")
    if diagnostic_steps is not None and (device_name != "cpu" or diagnostic_steps < 1):
        raise ValueError("Partial epochs are CPU diagnostic runs only")
    if device_name not in ("cpu", "cuda"):
        raise ValueError("Expected cpu or cuda")
    device = torch.device(device_name)
    if device_name == "cuda" and not torch.cuda.is_available():
        raise ValueError("A GPU is required for this device setting")
    if device_name == 'cuda':
        actual = (platform.python_version(), str(torch.__version__), np.__version__, torch.cuda.get_device_name(0))
        if actual != ('3.12.13', '2.11.0+cu128', '2.0.2', 'Tesla T4'):
            raise ValueError('Use the recorded, common pilot runtime: ' + str(actual))
    data, common = read_arrays(root / 'outputs/track_b/ciao/common')
    arrays, split = read_arrays(root / 'outputs/track_b/ciao/seed_42')
    if split['seed'] != 42 or split['common_id'] != common['artifact_id']:
        raise ValueError('Pilot input identity differs')
    rows = positive_rows(data, arrays, arm)
    all_pairs = data['pairs'][arrays['train']]
    train_pairs = data['pairs'][rows]
    users, items = len(data['user_ids']), len(data['item_ids'])
    counts = arrays['user_activity']
    positive_counts = np.sort(counts[counts > 0])
    tau = max(1, int(positive_counts[(len(positive_counts) + 2) // 3 - 1]))
    configure_numerics()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    seed_all(42)
    if arm == 'gated_positive':
        model = ActivityGatedSocialResidual(users, items, all_pairs, data['edges'], counts,
            dimension=8, layers=3, gate_cap=SETTINGS['gate_cap'], tau=tau).to(device)
    else:
        model = LightGCN(users, items, all_pairs, 8, 3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS['learning_rate'])
    source = {p.relative_to(root).as_posix(): digest(p) for base in ('src', 'configs')
              for p in (root / base).rglob('*') if p.is_file() and p.suffix in ('.py', '.yaml', '.json')}
    binding = dict(study='unmeasured_revision_v1_pilot', arm=arm, settings=SETTINGS,
        common_id=common['artifact_id'], split_id=split['artifact_id'], source_id=identity(source),
        training_pairs=len(rows), propagation_pairs=len(all_pairs), tau=tau,
        negative_exclusion='all observed training pairs, including low ratings',
        diagnostic_steps=diagnostic_steps, device=device_name, python=platform.python_version(),
        torch=str(torch.__version__), numpy=np.__version__,
        gpu=torch.cuda.get_device_name(0) if device_name == 'cuda' else None,
        numerics=dict(deterministic_algorithms=True, cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG']))
    output.mkdir(parents=True, exist_ok=True)
    last = output / 'last.pt'
    logs = []
    best = None
    if last.exists():
        import json
        record = json.loads((output / 'report.json').read_text())
        if digest(last) != record['last_checkpoint_sha256']:
            raise ValueError('Saved checkpoint hash differs; restore a complete verified snapshot')
        state = torch.load(last, map_location='cpu', weights_only=False)
        if state['binding'] != binding or state['epoch'] > epochs:
            raise ValueError('Checkpoint identity/environment/budget differs')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        logs, best = state['logs'], state['best']
        torch.set_rng_state(state['torch_rng'])
        random.setstate(state['python_rng'])
        if device_name == 'cuda':
            torch.cuda.set_rng_state(state['cuda_rng'])
    exclusions = known_sets(all_pairs, users)
    for epoch in range(len(logs) + 1, epochs + 1):
        rng = np.random.default_rng([42, epoch, 20261123])
        order = rng.permutation(len(train_pairs))
        if diagnostic_steps is not None:
            order = order[:diagnostic_steps * SETTINGS['batch_size']]
        started = time.perf_counter()
        model.train()
        loss_sum, steps = 0., 0
        for start in range(0, len(order), SETTINGS['batch_size']):
            batch = train_pairs[order[start:start + SETTINGS['batch_size']]]
            negatives = negative_samples(rng, batch[:, 0], arrays['catalogue'], exclusions)
            u, i = torch.as_tensor(batch, dtype=torch.long, device=device).unbind(1)
            j = torch.as_tensor(negatives, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.bpr(u, i, j, SETTINGS['regularization'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite revision objective')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('Nonfinite revision gradient')
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
            steps += 1
        if device_name == 'cuda':
            torch.cuda.synchronize()
        log = dict(epoch=epoch, examples=len(order), steps=steps,
                   mean_objective=loss_sum / len(order), train_seconds=time.perf_counter() - started)
        if arm == 'gated_positive':
            with torch.no_grad():
                base = LightGCN.propagate(model)
                weights, message, gates = model.social_components(base)
                active = model.activity > 0
                residual = gates[:, None] * (message - base[:users])
                relative = residual.norm(dim=1) / base[:users].norm(dim=1).clamp_min(1e-12)
                log['social_diagnostic'] = dict(mean_gate=float(gates[active].mean()),
                    max_gate=float(gates.max()), mean_relative_user_vector_change=float(relative[active].mean()),
                    positive_weight_edge_fraction=float((weights > 0).float().mean()))
        if diagnostic_steps is None and epoch % SETTINGS['validation_every'] == 0:
            started = time.perf_counter()
            validation = evaluate_validation(model, data, arrays, device)
            log.update(validation=validation['metrics'],
                       validation_seconds=time.perf_counter() - started)
            value = log['validation']['ndcg@20']
            if best is None or value > best['ndcg20']:
                best = dict(epoch=epoch, ndcg20=value)
                temp = output / 'best.writing'
                torch.save(dict(binding=binding, epoch=epoch, model=model.state_dict()), temp)
                os.replace(temp, output / 'best.pt')
                write_json(output / 'selected_validation.json', validation)
        temp = output / 'last.writing'
        torch.save(dict(binding=binding, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
            logs=logs + [log], best=best, torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state(0) if device_name == 'cuda' else None), temp)
        os.replace(temp, last)
        logs.append(log)
        write_json(output / 'report.json', dict(binding=binding, epochs=logs, best=best,
            status='diagnostic_only' if diagnostic_steps is not None else 'pilot_finished' if epoch == SETTINGS['epoch_cap'] else 'pilot_paused',
            last_checkpoint_sha256=digest(last), test_scored=False, final_result=False))
        print(arm, log, flush=True)
    return output / 'report.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--diagnostic-steps', type=int)
    args = parser.parse_args()
    print(run(args.root, args.output, arm=args.arm, device_name=args.device, epochs=args.epochs,
              diagnostic_steps=args.diagnostic_steps))
