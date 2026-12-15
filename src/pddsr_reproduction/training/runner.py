import copy
import os
import json
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import psutil
import scipy
import torch
from torch.nn import functional as F
from ..utils import write_json, identity, digest
from ..models.pddsr import PDDSR, TrainingGraph
from ..models.components import denoise, smooth_confidence, should_refresh
from ..data.prepare import load_prepared
from ..evaluation.candidates import known_sets
from ..evaluation.runner import evaluate, load_candidates
from ..utils.execution import execution_settings,apply_execution,configure_numerics
from ..utils.backup import sync_run


def now():
    return datetime.now(timezone.utc).isoformat()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device):
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA explicitly requested but unavailable')
    if device not in ('cpu', 'cuda'):
        raise ValueError('Use explicit cpu or cuda')
    if device=='cuda':torch.cuda.set_device(0)
    return torch.device(device)


def restore_active_cuda_rng(states):
    # Only visible device0 is used. A restored session may expose fewer GPUs.
    # torch.load(map_location='cuda') also moves saved CPU RNG tensors to CUDA;
    # the CUDA generator requires its state as a CPU ByteTensor.
    if states:torch.cuda.set_rng_state(states[0].cpu(),device=0)


def negative_samples(rng, owners, universe, exclusions):
    result = np.empty(len(owners), dtype=np.int64)
    for j, u in enumerate(owners):
        excluded = exclusions[int(u)]
        if len(excluded) >= len(universe) and all(int(i) in excluded for i in universe):
            raise ValueError('No valid training negative')
        while True:
            candidate = int(universe[rng.integers(len(universe))])
            if candidate not in excluded:
                result[j] = candidate
                break
    return result


@torch.no_grad()
def graph_confidence(model, graph, chunk=1024):
    model.eval()
    # Encode each complete history ONCE per refresh; scalar pair readout is cheap.
    encoded = model.confidence.encode_histories(np.arange(graph.n_users), graph, model.item_embedding)
    result = []
    for a in range(0, len(graph.edges), chunk):
        pairs = graph.edges[a:a+chunk]
        tokens = encoded[model.tensor(pairs)].reshape(len(pairs), -1)
        result.append(model.confidence.readout(tokens).squeeze(-1).cpu())
    return torch.cat(result) if result else torch.empty(0)


def refresh(model, graph, old, config, execution=None):
    settings=execution_settings(execution)
    current = graph_confidence(model, graph, settings['confidence_batch'])
    smooth = smooth_confidence(old, current, config['beta'])
    candidate_mask = None if config['edge_restoration'] else graph.retained_mask
    mask, ratios = denoise(graph.edges, smooth.numpy(), graph.n_users,
        config['epsilon'], config['gamma'], config['H'], config['pruning_rounding'],
        config['log_operator'], candidate_mask)
    graph.set_retained(mask)
    return smooth, dict(retained_edges=int(mask.sum()), min_ratio=float(ratios.min()), max_ratio=float(ratios.max()))


def code_id(root):
    from ..utils import digest
    files = sorted((Path(root)/'src/pddsr_reproduction').rglob('*.py'))
    return identity({p.relative_to(root).as_posix(): digest(p) for p in files})


def save_checkpoint(path, model, optimizer, graph, smooth, epoch, best, bad_epochs, config, info, rng, manifest):
    # Trusted LOCAL checkpoints only; arbitrary pickle checkpoints are not accepted.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_name(path.name+'.writing')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), retained=graph.retained_mask,
        smooth=smooth, epoch=epoch, best=best, bad_epochs=bad_epochs, config=config,
        preparation_id=info['preparation_id'], dataset=info['dataset'], numpy_rng=rng.bit_generator.state,
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        python_rng=random.getstate(), manifest=manifest), temporary)
    os.replace(temporary,path)


def train(root, dataset, config, device='cpu', run_kind='full', resume=None, max_steps=None,
          execution=None,durable_root=None,epochs_this_session=None):
    started = time.perf_counter()
    invocation_start = now()
    root = Path(root)
    settings=execution_settings(execution)
    configure_numerics()
    if epochs_this_session is not None and epochs_this_session<1:
        raise ValueError('Session epoch budget must be positive; it does not change scientific cap')
    if config['dataset'] != dataset:
        raise ValueError('Dataset/config mismatch')
    if run_kind == 'full' and max_steps is not None:
        raise ValueError('Reduced-step runs MUST be labeled pilot')
    resolve_device(device)
    torch.set_num_threads(config['cpu_threads'])
    seed_all(config['training_seed'])
    data, splits, info = load_prepared(root, dataset)
    if info['split_seed'] != config['split_seed']:
        raise ValueError('Prepared split seed differs from declared configuration')
    graph = TrainingGraph(data, splits, config['history_order'])
    model = PDDSR(data, config).to(device)
    apply_execution(model,settings)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], weight_decay=0)
    rng = np.random.default_rng(config['training_seed'])
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = root/'outputs/checkpoints'/dataset/run_kind/stamp
    if resume:
        preliminary=torch.load(resume,map_location='cpu',weights_only=False)
        if (preliminary['dataset']!=dataset or preliminary['preparation_id']!=info['preparation_id']
                or preliminary['config']!=config or preliminary['manifest']['run_kind']!=run_kind
                or preliminary['manifest']['code_sha256']!=code_id(root)):
            raise ValueError('Resume dataset/preparation/config/source mismatch (existing manifest preserved)')
        del preliminary
    if resume and Path(resume).resolve().parent.parent== (root/'outputs/checkpoints'/dataset/run_kind).resolve():
        folder=Path(resume).resolve().parent  # same best/last pair, not another copy per resumed epoch
    folder.mkdir(parents=True,exist_ok=True)
    manifest = dict(dataset=dataset, run_kind=run_kind, preparation_id=info['preparation_id'],
        input_hashes=info['input_hashes'], split_seed=info['split_seed'], training_seed=config['training_seed'],
        candidate_seed=config['candidate_seed'], configuration=config, device=device, start=invocation_start, status='running',
        code_sha256=code_id(root), python=platform.python_version(),
        dependencies=dict(torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__, psutil=psutil.__version__),
        gpu_model=torch.cuda.get_device_name(0) if device=='cuda' else None,
        checkpoint=str(folder.relative_to(root)/('best.pt' if run_kind=='full' else 'last.pt')),
        selection='validation NDCG_standard@10' if run_kind=='full' else 'none (pilot)',
        execution=settings,epochs_this_session=epochs_this_session,
        calibration='none; fixed reconstruction configuration',
        max_steps=max_steps, deterministic='seeded RNG, dropout0, fixed ties; no guarantee of cross-platform bitwise equality')
    manifest_path = folder/'manifest.json'
    write_json(manifest_path, manifest)
    known = known_sets(graph.train, graph.n_users)
    catalogue = np.flatnonzero(data['item_count'] > 0)
    social_exclusion = [set([u]) for u in range(graph.n_users)]
    for u, v in graph.edges:
        social_exclusion[u].add(int(v))
    user_universe = np.arange(graph.n_users)
    start_epoch, best, bad_epochs, smooth = 1, -float('inf'), 0, None
    memory_peak = psutil.Process().memory_info().rss
    logs = json.loads((folder/'learning_log.json').read_text()) if resume and (folder/'learning_log.json').exists() else []
    steps = 0
    try:
        if resume:
            state = torch.load(resume, map_location=device, weights_only=False)
            if state['dataset'] != dataset or state['preparation_id'] != info['preparation_id'] or state['config'] != config:
                raise ValueError('Checkpoint dataset/preparation/config mismatch')
            if state['manifest']['run_kind'] != run_kind:
                raise ValueError('Cannot relabel a pilot/smoke checkpoint as full')
            if state['manifest']['code_sha256']!=manifest['code_sha256']:
                raise ValueError('Resume source version mismatch')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            graph.set_retained(state['retained'])
            smooth = state['smooth'].cpu() if state['smooth'] is not None else None
            start_epoch, best, bad_epochs = state['epoch']+1, state['best'], state['bad_epochs']
            steps = state['manifest'].get('optimizer_steps',0)
            manifest['selected_epoch'] = state['manifest'].get('selected_epoch')
            rng.bit_generator.state = state['numpy_rng']
            torch.set_rng_state(state['torch_rng'].cpu())
            random.setstate(state['python_rng'])
            if device == 'cuda' and state['cuda_rng']:
                restore_active_cuda_rng(state['cuda_rng'])
            manifest['resumed_from'] = str(Path(resume))
            # Preserve the previous best checkpoint if no later improvement occurs.
            previous_best = Path(resume).parent/'best.pt'
            if previous_best.exists() and previous_best.resolve()!=(folder/'best.pt').resolve():
                import shutil
                shutil.copy2(previous_best, folder/'best.pt')
        if run_kind == 'full':
            vr, vc, cm = load_candidates(root, dataset, 'validation', info['preparation_id'])
            if cm['seed'] != config['candidate_seed']:
                raise ValueError('Validation candidate seed differs from configuration')
            manifest['validation_candidate_id'] = cm['candidate_id']
            if resume and state['manifest'].get('validation_candidate_id')!=cm['candidate_id']:
                raise ValueError('Resume validation candidates changed')
            if device=='cuda':
                from ..experiments.gpu_preflight import require_preflight
                manifest['preflight_id']=require_preflight(root,dataset,config,info,cm,settings)
            # Declare fixed protocol before the first optimizer step.
            write_json(folder/'frozen_protocol.json', dict(config=config, preparation_id=info['preparation_id'],
                validation_candidate_id=cm['candidate_id'], selection='NDCG_standard@10',
                policy='raw reconstruction, not paper-matched; no test tuning; no calibration',
                stopping='10 consecutive validation epochs without strict improvement; cap100',
                code_sha256=manifest['code_sha256']))
        epoch=start_epoch-1
        session_epochs=0
        for epoch in range(start_epoch, config['epochs']+1):
            if bad_epochs>=config['patience']:
                epoch-=1
                break
            # Init old confidence at epoch0 only when a refresh is actually due
            # within this run; it must precede any model parameter updates.
            if smooth is None and config['epochs'] >= config['refresh_interval'] and run_kind == 'full':
                smooth = graph_confidence(model, graph, settings['confidence_batch'])
            epoch_start = time.perf_counter()
            model.train()
            permutation = rng.permutation(len(graph.train))
            total_loss, epoch_steps = 0., 0
            for a in range(0, len(permutation), config['batch_size']):
                batch = graph.train[permutation[a:a+config['batch_size']]]
                users, pos = batch[:, 0], batch[:, 1]
                neg = negative_samples(rng, users, catalogue, known)
                social_n = min(len(batch), config.get('social_batch_size', config['batch_size']))
                edge_rows = rng.integers(len(graph.edges), size=social_n)
                social_pos = graph.edges[edge_rows]
                social_neg = np.column_stack((social_pos[:, 0], negative_samples(rng, social_pos[:, 0], user_universe, social_exclusion)))
                optimizer.zero_grad(set_to_none=True)
                scores = model.score(np.r_[users, users], np.r_[pos, neg], graph)
                bpr = F.softplus(-(scores[:len(users)]-scores[len(users):])).sum()
                q = model.confidence(np.concatenate((social_pos, social_neg)), graph, model.item_embedding)
                bce = F.softplus(-q[:social_n]).sum() + F.softplus(q[social_n:]).sum()
                loss = config['alpha']*bce + (1-config['alpha'])*bpr
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite objective')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise FloatingPointError('Nonfinite gradient')
                optimizer.step()
                total_loss += float(loss.detach())
                epoch_steps += 1
                steps += 1
                memory_peak = max(memory_peak, psutil.Process().memory_info().rss)
                if max_steps is not None and steps >= max_steps:
                    break
            log = dict(epoch=epoch, steps=epoch_steps, loss_sum=total_loss,
                training_seconds=time.perf_counter()-epoch_start)
            manifest['optimizer_steps'] = steps
            if should_refresh(epoch, config['refresh_interval']):
                if smooth is None:
                    raise ValueError('Initial confidence absent: use full run or dedicated smoke refresh test')
                smooth, log['refresh'] = refresh(model, graph, smooth, config,settings)
            if run_kind == 'full':
                validation_start = time.perf_counter()
                metrics = evaluate(model, graph, data, splits['validation'], vr, vc,execution=settings)
                log['validation'], log['validation_seconds'] = metrics, time.perf_counter()-validation_start
                value = metrics['NDCG_standard@10']
                improved = value > best
                if improved:
                    best, bad_epochs = value, 0
                    manifest['selected_epoch'] = epoch
                    save_checkpoint(folder/'best.pt', model, optimizer, graph, smooth, epoch, best, bad_epochs, config, info, rng, manifest)
                else:
                    bad_epochs += 1
            else:
                manifest['selected_epoch'] = None
            save_checkpoint(folder/'last.pt', model, optimizer, graph, smooth, epoch, best, bad_epochs, config, info, rng, manifest)
            logs.append(log)
            write_json(folder/'learning_log.json', logs)
            manifest['last_completed_epoch']=epoch
            write_json(manifest_path,manifest)
            sync_run(folder,durable_root,dataset)
            session_epochs+=1
            print(json.dumps(dict(dataset=dataset, kind=run_kind, **log)), flush=True)
            if bad_epochs >= config['patience'] or (max_steps is not None and steps >= max_steps):
                break
            if epochs_this_session is not None and session_epochs>=epochs_this_session:
                break
        scientifically_complete=epoch>=config['epochs'] or bad_epochs>=config['patience']
        manifest['status'] = ('completed' if scientifically_complete else 'incomplete_session_budget') if run_kind=='full' else 'completed_pilot'
        manifest['stop_reason']='epoch_cap' if epoch>=config['epochs'] else 'validation_patience' if bad_epochs>=config['patience'] else 'session_budget_or_pilot'
        manifest['completed_epochs'] = epoch if max_steps is None else 0
        manifest['optimizer_steps'] = steps
        manifest['peak_sampled_process_rss_bytes'] = memory_peak
        manifest['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated() if device == 'cuda' else None
        manifest['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved() if device == 'cuda' else None
        manifest['checkpoint_bytes'] = (folder/'last.pt').stat().st_size
    except BaseException as exc:
        manifest['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        manifest['end'] = now()
        manifest['wall_seconds'] = time.perf_counter()-started
        write_json(manifest_path, manifest)
        sync_run(folder,durable_root,dataset)
    return manifest_path


def evaluate_checkpoint(root, dataset, checkpoint_path, device='cpu', partition='test',execution=None):
    resolve_device(device)
    configure_numerics()
    settings=execution_settings(execution)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    data, splits, info = load_prepared(root, dataset)
    if state['dataset'] != dataset or state['preparation_id'] != info['preparation_id']:
        raise ValueError('Checkpoint/preparation mismatch')
    if state['manifest']['run_kind'] != 'full':
        raise ValueError('Smoke/pilot checkpoints cannot enter final comparison')
    if state['manifest']['code_sha256'] != code_id(Path(root)):
        raise ValueError('Checkpoint/source version mismatch; use the training code version or document an invalidation')
    if partition == 'test' and state['epoch'] != state['manifest'].get('selected_epoch'):
        raise ValueError('Final test requires the validation-selected checkpoint')
    completed_manifest=json.loads((Path(checkpoint_path).parent/'manifest.json').read_text())
    if partition=='test' and completed_manifest['status']!='completed':
        raise ValueError('Final test requires a scientifically completed training run')
    if partition=='test' and state['epoch']!=completed_manifest['selected_epoch']:
        raise ValueError('Checkpoint does not match the completed run selection')
    config = state['config']
    torch.set_num_threads(config['cpu_threads'])
    graph = TrainingGraph(data, splits, config['history_order'])
    graph.set_retained(state['retained'])
    model = PDDSR(data, config).to(device)
    apply_execution(model,settings)
    model.load_state_dict(state['model'])
    rows, candidates, cm = load_candidates(root, dataset, partition, info['preparation_id'])
    if cm['seed'] != config['candidate_seed']:
        raise ValueError('Evaluation candidate seed differs from frozen configuration')
    start = time.perf_counter()
    if device=='cuda':
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    metrics = evaluate(model, graph, data, splits[partition], rows, candidates,execution=settings)
    if device=='cuda':torch.cuda.synchronize()
    keys=data['ratings'][:,0]*graph.n_items+data['ratings'][:,1]
    train_keys=np.unique(keys[splits['train']])
    overlap=int(np.isin(keys[rows],train_keys).sum())
    report = dict(dataset=dataset, preparation_id=info['preparation_id'], candidate_id=cm['candidate_id'],
        partition=partition, checkpoint=str(Path(checkpoint_path)),checkpoint_sha256=digest(checkpoint_path), selected_epoch=state['epoch'],
        run_kind='full', metrics=metrics, wall_seconds=time.perf_counter()-start, device=device,
        selection='validation NDCG_standard@10', status='measured_unmatched_reconstruction',
        training_status=completed_manifest['status'],code_sha256=state['manifest']['code_sha256'],
        execution=settings,ranking_label='all approved raw-row cases; training-overlap positives INCLUDED',
        ranking_training_overlap_cases=overlap,ranking_nonoverlap_cases=len(rows)-overlap,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else None,
        units='raw rating units for MAE/RMSE; fractions for ranking', run_count=1)
    output = Path(root)/'outputs/metrics'/dataset/f'{Path(checkpoint_path).parent.name}_{partition}.json'
    write_json(output, report)
    return output
