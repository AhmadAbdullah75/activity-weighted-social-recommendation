import json
import time
from pathlib import Path
import numpy as np
import psutil
import torch
from torch.nn import functional as F
from ..data.prepare import split_rows, training_statistics
from ..models.pddsr import PDDSR, TrainingGraph
from ..training.runner import seed_all, refresh, graph_confidence, resolve_device
from ..evaluation.runner import representation_cache, score_cached
from ..evaluation.metrics import rating_metrics, ranking_metrics, positive_ranks
from ..utils import write_json


def tiny_data(dataset, seed=42):
    rng = np.random.default_rng(seed)
    n_users, n_items = 12, 300
    ratings = []
    for u in range(n_users):
        for i in rng.choice(n_items, 32, replace=False):
            ratings.append([u, i, int(rng.integers(1, 6))])
    ratings = np.array(ratings, dtype=np.int64)
    if dataset == 'ciao':
        ratings[0, 2] = 0
    edges = np.array([[u, (u+j)%n_users] for u in range(n_users) for j in range(1, 9)])
    splits = split_rows(len(ratings), seed)
    um, im, uc, ic, ub, ib = training_statistics(ratings, splits['train'], n_users, n_items)
    return dict(ratings=ratings, edges=edges,user_ids=np.arange(n_users),item_ids=np.arange(n_items),
        user_mean=um,item_mean=im,user_count=uc,item_count=ic,user_bias=ub,item_bias=ib), splits


def smoke(root, dataset, config, device='cpu'):
    resolve_device(device)
    torch.set_num_threads(config['cpu_threads'])
    seed_all(42)
    start = time.perf_counter()
    data, splits = tiny_data(dataset)
    graph = TrainingGraph(data, splits, config['history_order'])
    model = PDDSR(data, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    initial_confidence = graph_confidence(model, graph, 32)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    batch = graph.train[:16]
    users, positives = batch[:, 0], batch[:, 1]
    # Choose true unseen TRAIN items, no held-out statistics used.
    negatives = np.array([next(i for i in range(graph.n_items) if i not in set(graph.train[graph.train[:,0]==u,1])) for u in users])
    losses = []
    for epoch in range(1, 6):
        model.train()
        optimizer.zero_grad()
        score = model.score(np.r_[users,users], np.r_[positives,negatives], graph)
        pairs = graph.edges[:16]
        neg_pairs = np.column_stack((pairs[:,0],pairs[:,0])) # self links absent in synthetic graph
        q = model.confidence(np.r_[pairs,neg_pairs], graph, model.item_embedding)
        loss = .5*(F.softplus(-q[:16]).sum()+F.softplus(q[16:]).sum()) + .5*F.softplus(-(score[:16]-score[16:])).sum()
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        losses.append(float(loss.detach()))
    smoothed, refresh_info = refresh(model, graph, initial_confidence, config)
    assert any(not torch.equal(before[k], p) for k,p in model.named_parameters())
    assert any(not torch.equal(before[k], p) for k,p in model.named_parameters() if k.startswith('confidence.'))
    model.eval()
    with torch.no_grad():
        predictions = model.score(users, positives, graph)
        cache = representation_cache(model, graph, batch=7)
        cached = score_cached(model, users, positives, cache, chunk=3)
    np.testing.assert_allclose(predictions.cpu().numpy(), cached, atol=1e-6)
    folder = Path(root)/'outputs/checkpoints'/dataset/'smoke'
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),retained=graph.retained_mask,
        smooth=smoothed,config=config,run_kind='synthetic_smoke',dataset=dataset), folder/'smoke.pt')
    loaded = PDDSR(data,config).to(device)
    state = torch.load(folder/'smoke.pt',map_location=device,weights_only=False)
    loaded.load_state_dict(state['model'])
    loaded.eval()
    with torch.no_grad():
        restored = loaded.score(users,positives,graph)
    torch.testing.assert_close(predictions,restored,atol=1e-7,rtol=1e-6)
    report = dict(dataset=dataset,run_kind='synthetic_smoke',status='passed',device=device,
        synthetic_rating_rows=len(data['ratings']),epochs=5,losses=losses,refresh=refresh_info,
        checkpoint_reload_equivalent=True,chunked_scores_equivalent=True,
        trainable_parameters=sum(p.numel() for p in model.parameters()),
        wall_seconds=time.perf_counter()-start,process_rss_bytes=psutil.Process().memory_info().rss,
        checkpoint_bytes=(folder/'smoke.pt').stat().st_size,
        note='Synthetic correctness only; not supplied-dataset accuracy or full experiment')
    write_json(Path(root)/'outputs/logs'/dataset/'smoke.json',report)
    print(json.dumps(report),flush=True)
    return report
