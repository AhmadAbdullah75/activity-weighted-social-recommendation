"""Real-data CUDA gate. CPU diagnostics can test orchestration but never pass this gate."""
import copy
import gc
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from ..data.prepare import load_prepared
from ..evaluation.candidates import known_sets
from ..evaluation.runner import load_candidates,evaluate
from ..models.pddsr import PDDSR,TrainingGraph
from ..training.runner import seed_all,negative_samples,graph_confidence,refresh,code_id
from ..utils import identity,write_json
from ..utils.execution import execution_settings,apply_execution,configure_numerics

TOLERANCES=dict(output_atol=1e-5,output_rtol=1e-4,gradient_atol=1e-4,gradient_rtol=1e-3)


def gpu_identity():
    p=torch.cuda.get_device_properties(0)
    return dict(name=p.name,total_memory_bytes=p.total_memory,capability=list(torch.cuda.get_device_capability(0)),
                torch_version=torch.__version__,cuda_version=torch.version.cuda,device_index=0)


def binding(root,dataset,config,info,cm,settings):
    return dict(dataset=dataset,configuration=config,preparation_id=info['preparation_id'],
        input_hashes=info['input_hashes'],validation_candidate_id=cm['candidate_id'],
        code_sha256=code_id(Path(root)),execution=settings)


def require_preflight(root,dataset,config,info,cm,settings):
    path=Path(root)/'outputs/preflight'/dataset/'cuda.json'
    report=json.loads(path.read_text())
    if report.get('status')!='passed' or report.get('device')!='cuda':
        raise ValueError('A successful real CUDA preflight is required before full CUDA training')
    if report['binding']!=binding(root,dataset,config,info,cm,settings) or report['gpu']!=gpu_identity():
        raise ValueError('CUDA preflight is stale or incompatible with code/data/config/candidates/execution/GPU')
    return report['preflight_id']


def measured(report,name,device,operation):
    if device=='cuda':
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    try:
        result=operation()
        if device=='cuda':torch.cuda.synchronize()
        report['phases'][name]=dict(status='passed',wall_seconds=time.perf_counter()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else None)
        print(json.dumps(dict(dataset=report['dataset'],phase=name,**report['phases'][name])),flush=True)
        return result
    except BaseException as exc:
        report['phases'][name]=dict(status='failed',error=f'{type(exc).__name__}: {exc}',
            wall_seconds=time.perf_counter()-started,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if device=='cuda' else None)
        raise


def sampled_batch(graph,data,config):
    rng=np.random.default_rng(config['training_seed'])
    batch=graph.train[rng.permutation(len(graph.train))[:config['batch_size']]]
    known=known_sets(graph.train,graph.n_users)
    neg=negative_samples(rng,batch[:,0],np.flatnonzero(data['item_count']>0),known)
    social=graph.edges[rng.integers(len(graph.edges),size=len(batch))]
    exclusions=[{u} for u in range(graph.n_users)]
    for u,v in graph.edges: exclusions[u].add(int(v))
    sn=negative_samples(rng,social[:,0],np.arange(graph.n_users),exclusions)
    return batch,neg,social,np.column_stack((social[:,0],sn))


def objective(model,graph,sample,config):
    batch,negative,social,unobserved=sample
    users,pos=batch[:,0],batch[:,1]
    scores=model.score(np.r_[users,users],np.r_[pos,negative],graph)
    q=model.confidence(np.r_[social,unobserved],graph,model.item_embedding)
    n=len(batch)
    loss=config['alpha']*(F.softplus(-q[:n]).sum()+F.softplus(q[n:]).sum())
    loss=loss+(1-config['alpha'])*F.softplus(-(scores[:n]-scores[n:])).sum()
    return loss,scores,q


def close(a,b,gradient=False):
    atol=TOLERANCES['gradient_atol' if gradient else 'output_atol']
    rtol=TOLERANCES['gradient_rtol' if gradient else 'output_rtol']
    torch.testing.assert_close(a.detach().cpu(),b.detach().cpu(),atol=atol,rtol=rtol)
    return float((a.detach().cpu()-b.detach().cpu()).abs().max()) if a.numel() else 0.


def exercise(root,dataset,config,device,execution=None):
    """Shared with CPU-only orchestration tests. CPU status is explicitly diagnostic."""
    root=Path(root)
    settings=execution_settings(execution)
    configure_numerics();seed_all(config['training_seed']);torch.set_num_threads(config['cpu_threads'])
    data,splits,info=load_prepared(root,dataset)
    rows,candidates,cm=load_candidates(root,dataset,'validation',info['preparation_id'])
    if cm['seed']!=config['candidate_seed'] or info['split_seed']!=config['split_seed']:
        raise ValueError('Configuration seed mismatch')
    graph=TrainingGraph(data,splits,config['history_order'])
    cpu=PDDSR(data,config).cpu()
    model=PDDSR(data,config).to(device)
    model.load_state_dict(cpu.state_dict())
    apply_execution(cpu,settings);apply_execution(model,settings)
    report=dict(dataset=dataset,device=device,status='running',phases={},tolerances=TOLERANCES,
        binding=binding(root,dataset,config,info,cm,settings),gpu=gpu_identity() if device=='cuda' else None,
        numeric_policy='float32; TF32 disabled; no autocast; seeded RNG; dropout0',
        full_histories=True,all_validation_cases=True,validation_cases=len(rows),
        original_candidate_edges=len(graph.edges),training_batch_size=config['batch_size'])
    output=root/'outputs/preflight'/dataset/('cuda.json' if device=='cuda' else 'cpu_diagnostic.json')
    write_json(output,report)
    started=time.perf_counter()
    try:
        sample=sampled_batch(graph,data,config)
        optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],weight_decay=0)
        cpu_optimizer=torch.optim.Adam(cpu.parameters(),lr=config['learning_rate'],weight_decay=0)
        def cpu_reference():
            cpu.train();cpu_optimizer.zero_grad(set_to_none=True)
            loss,scores,q=objective(cpu,graph,sample,config)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite CPU objective')
            loss.backward()
            return loss.detach(),scores.detach(),q.detach()
        reference=measured(report,'cpu_reference_forward_backward',device,cpu_reference)
        old=measured(report,'complete_initial_graph_confidence',device,
            lambda:graph_confidence(model,graph,settings['confidence_batch']))
        def forward_backward():
            model.train();optimizer.zero_grad(set_to_none=True)
            loss,scores,q=objective(model,graph,sample,config)
            loss.backward()
            errors=dict(loss=close(reference[0],loss),rating_scores=close(reference[1],scores),confidence=close(reference[2],q))
            gradient_max=0.
            for (name,a),(name2,b) in zip(cpu.named_parameters(),model.named_parameters()):
                assert name==name2
                if (a.grad is None)!=(b.grad is None):raise AssertionError('Gradient presence mismatch: '+name)
                if b.grad is not None:
                    if not torch.isfinite(b.grad).all():raise FloatingPointError('Nonfinite gradient: '+name)
                    gradient_max=max(gradient_max,close(a.grad,b.grad,True))
            before=model.predictor[0].weight.detach().clone()
            optimizer.step();cpu_optimizer.step()
            assert not torch.equal(before,model.predictor[0].weight)
            model.eval();cpu.eval()
            with torch.no_grad():
                for a,b in zip(objective(cpu,graph,sample,config),objective(model,graph,sample,config)):
                    close(a,b)
            return dict(max_absolute_errors=errors,max_gradient_absolute_error=gradient_max,parameter_update=True)
        report['equivalence']=measured(report,'device_forward_backward_equivalence',device,forward_backward)
        def reload():
            model.eval()
            with torch.no_grad():expected=objective(model,graph,sample,config)[1].detach()
            with tempfile.TemporaryDirectory(prefix='pddsr_preflight_') as temporary:
                path=Path(temporary)/'reload.pt'
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),retained=graph.retained_mask),path)
                state=torch.load(path,map_location=device,weights_only=False)
                restored=PDDSR(data,config).to(device);apply_execution(restored,settings)
                restored.load_state_dict(state['model']);restored.eval()
                opt=torch.optim.Adam(restored.parameters(),lr=config['learning_rate']);opt.load_state_dict(state['optimizer'])
                with torch.no_grad():actual=objective(restored,graph,sample,config)[1]
                close(expected,actual)
                assert np.array_equal(state['retained'],graph.retained_mask)
            return True
        report['checkpoint_reload']=measured(report,'checkpoint_reload',device,reload)
        def longest():
            lengths=np.array([len(h) for h in graph.histories])
            maximum=int(lengths.max());users=np.flatnonzero(lengths==maximum)
            # All longest ties, independently; never truncate a single sequence.
            for u in users:
                model.train();optimizer.zero_grad(set_to_none=True)
                h=model.confidence.encode_histories(np.array([u]),graph,model.item_embedding)
                h.square().sum().backward()
                assert torch.isfinite(h).all()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                optimizer.zero_grad(set_to_none=True)
            return dict(maximum_complete_history=maximum,users=users.tolist(),histories_tested=len(users),forward_backward=True)
        report['longest_histories']=measured(report,'longest_complete_histories',device,longest)
        def complete_refresh():
            _,stats=refresh(model,graph,old,config,settings)
            assert len(graph.retained_mask)==len(graph.edges)
            return stats
        report['refresh']=measured(report,'complete_graph_refresh',device,complete_refresh)
        report['validation_metrics_diagnostic_only']=measured(report,'complete_validation',device,
            lambda:evaluate(model,graph,data,splits['validation'],rows,candidates,execution=settings))
        report['status']='passed' if device=='cuda' else 'cpu_diagnostic_passed_NOT_CUDA'
        report['preflight_id']=identity(dict(binding=report['binding'],gpu=report['gpu'],tolerances=TOLERANCES))
    except BaseException as exc:
        report['status']='failed'
        report['error']=f'{type(exc).__name__}: {exc}'
        report['recovery']='Investigate equivalent execution packing only. Change execution JSON, rerun all preflight phases. Never truncate histories, change batch1024 objective or reduce populations.'
        raise
    finally:
        report['wall_seconds']=time.perf_counter()-started
        write_json(output,report)
        del model,cpu,graph
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
    return output


def preflight(root,dataset,config,execution=None):
    if not torch.cuda.is_available():
        write_json(Path(root)/'outputs/preflight'/dataset/'cuda.json',
            dict(dataset=dataset,status='not_run_no_cuda',device='cuda',gpu=None,
                 note='No GPU model, CUDA equivalence, refresh, validation or memory measurements were obtained.'))
        raise RuntimeError('CUDA unavailable; remote preflight and GPU training have NOT run')
    return exercise(root,dataset,config,'cuda',execution)
