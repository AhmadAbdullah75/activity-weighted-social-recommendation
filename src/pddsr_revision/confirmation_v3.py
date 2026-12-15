"""Fresh-split confirmation of activity-weighted item memory on DiffNet++."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from zipfile import ZipFile, ZIP_DEFLATED

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from pddsr_comparisons import pilot
from pddsr_comparisons.lightgcn import LightGCN
from pddsr_comparisons.diffnetpp import DiffNetPlusPlus
from pddsr_reproduction.utils.io import digest, identity, write_json
from pddsr_track_b.data import read_arrays
from pddsr_track_b.ranking import user_candidates, user_metrics

SEED = 271828
METHODS = ('lightgcn', 'diffnetpp')


def top20(scores, ids):
    k = min(20, len(ids))
    keep = np.argpartition(-scores, k-1)[:k]
    boundary = scores[keep].min()
    keep = np.flatnonzero(scores >= boundary)
    return keep[np.lexsort((ids[keep], -scores[keep]))][:k]


def training_memory(data, arrays):
    liked, friends = defaultdict(set), defaultdict(list)
    for row in arrays['train']:
        if data['ratings'][row] >= 4:
            u, i = data['pairs'][row]
            liked[int(u)].add(int(i))
    for u, v in data['edges']:
        friends[int(u)].append(int(v))
    memory = {}
    for u, neighbors in friends.items():
        weights = Counter()
        for v in neighbors:
            weight = 1 / np.sqrt(5 + float(arrays['user_activity'][v]))
            for item in liked[v]:
                weights[item] += weight
        memory[u] = (np.fromiter(weights, dtype=np.int32),
                     np.fromiter(weights.values(), dtype=np.float32))
    return memory


@torch.no_grad()
def evaluate(model, data, arrays, partition, memory, users=None):
    model.eval()
    raw = model.propagate()
    if isinstance(model, LightGCN):
        all_vectors = raw.cpu().numpy()
        user_vectors, item_vectors = all_vectors[:model.users], all_vectors[model.users:]
        arms = ('base',)
    else:
        user_vectors, item_vectors = (v.cpu().numpy() for v in raw)
        arms = ('base', 'uniform_friend_memory', 'activity_weighted_friend_memory')
    exports = {arm: [] for arm in arms}
    selected_users = arrays[partition+'_users'] if users is None else users
    for owner in selected_users:
        owner = int(owner)
        ids, targets = user_candidates(data, arrays, partition, owner)
        scores = item_vectors[ids] @ user_vectors[owner]
        scores_by_arm = {'base': scores}
        if len(arms) > 1:
            uniform = np.zeros(len(ids), dtype=np.float32)
            weighted = uniform.copy()
            items, weights = memory.get(owner, (np.empty(0,dtype=np.int32),np.empty(0,dtype=np.float32)))
            positions = np.searchsorted(ids, items)
            valid = positions < len(ids)
            valid[valid] &= ids[positions[valid]] == items[valid]
            uniform[positions[valid]] = 1
            weighted[positions[valid]] = weights[valid]
            weighted /= max(float(weighted.max(initial=0)), 1e-12)
            scale = 2.0 * float(scores.std())
            scores_by_arm.update(uniform_friend_memory=scores+scale*uniform,
                                 activity_weighted_friend_memory=scores+scale*weighted)
        for arm, values in scores_by_arm.items():
            ranked = ids[top20(values, ids)]
            exports[arm].append(dict(user=owner, candidates=len(ids), targets=len(targets),
                ranked_items=ranked.tolist(), **user_metrics(ranked, targets)))
    result = {}
    for arm, rows in exports.items():
        result[arm] = dict(partition=partition, population='full' if users is None else 'diagnostic_subset',
            eligible_users=len(arrays[partition+'_users']), evaluated_users=len(rows), per_user=rows,
            metrics={key:float(np.mean([r[key] for r in rows])) for key in rows[0] if '@' in key})
    baseline = result.pop('base')
    baseline['friend_variants'] = result
    return baseline


def verify(path, expected):
    with ZipFile(path) as z:
        if set(z.namelist()) != {'last.pt','report.json','selected_validation.json','confirmation.json'} or z.testzip():
            raise ValueError('Invalid confirmation archive members')
        job = json.loads(z.read('confirmation.json'))
        if job['protocol'] != expected:
            raise ValueError('Confirmation protocol differs')
        for name, wanted in job['files'].items():
            import hashlib
            if hashlib.sha256(z.read(name)).hexdigest() != wanted:
                raise ValueError('Checkpoint member hash differs')
        report = json.loads(z.read('report.json'))
        if report['status'] not in ('paused','completed') or [r['epoch'] for r in report['epochs']] != list(range(1,report['completed_epochs']+1)):
            raise ValueError('Epoch history differs')
        if report['completed_epochs'] > expected['cap']:
            raise ValueError('Epoch cap differs')
        return report


def train(root, backup, method, package_hash, *, device='cuda', cap=100, target=100,
          cadence=5, patience=4, diagnostic=False):
    root, backup = Path(root).resolve(), Path(backup).resolve()
    if method not in METHODS or not 1 <= target <= cap or (diagnostic and device != 'cpu'):
        raise ValueError('Invalid confirmation request')
    if not diagnostic and (cap,cadence,patience)!=(100,5,4):
        raise ValueError('Frozen schedule differs')
    data, common = read_arrays(root/'outputs/track_b/ciao/common')
    arrays, split = read_arrays(root/f'outputs/track_b/ciao/seed_{SEED}')
    if split['seed'] != SEED or split['common_id'] != common['artifact_id']:
        raise ValueError('Fresh split identity differs')
    # CPU diagnostics are checked exactly. GPU runs retain the old comparator's
    # numerical settings; they are not claimed bitwise repeatable on CUDA.
    protocol = dict(study='diffnet_item_memory_confirmation_v3', method=method, seed=SEED,
        cap=cap,cadence=cadence,patience=patience,package_sha256=package_hash,
        worker_sha256=digest(Path(__file__)),split_id=split['artifact_id'],
        diagnostic=diagnostic,device=device,bonus_strength=2.0,bonus_backbone='diffnetpp',
        selection='base validation NDCG@20; reuse identical selected DiffNet++ weights for both friend bonuses')
    memory = training_memory(data, arrays)
    def fast_evaluate(model, data, arrays, device, settings, users=None):
        return evaluate(model,data,arrays,'validation',memory,users)
    namespace = dict(pilot.run.__globals__, SEEDS=(SEED,), evaluate=fast_evaluate)
    worker = FunctionType(pilot.run.__code__, namespace, pilot.run.__name__,
                          pilot.run.__defaults__,pilot.run.__closure__)
    worker.__kwdefaults__ = copy.copy(pilot.run.__kwdefaults__)
    backup.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='fresh-confirmation-',dir=os.environ.get('PDDSR_WORK')) as temporary:
        output = Path(temporary)
        if backup.exists():
            prior = verify(backup,protocol)
            if prior['status']=='completed':
                print(method,'already completed; selected epoch',prior['selected_epoch'],flush=True)
                return prior
            with ZipFile(backup) as z:
                for name in ('last.pt','report.json','selected_validation.json'):
                    (output/name).write_bytes(z.read(name))
            start = prior['completed_epochs']
        else:
            start = 0
        print(method,'resuming after epoch',start,flush=True)
        for epoch in range(start+1,target+1):
            # One complete old comparator epoch, then a verified durable commit.
            with redirect_stdout(io.StringIO()):
                worker(root,output,SEED,device,epoch,cap,method=method,diagnostic=diagnostic,
                       validation_every=cadence,patience=patience)
            report = json.loads((output/'report.json').read_text())
            files = {name:digest(output/name) for name in ('last.pt','report.json','selected_validation.json')}
            write_json(output/'confirmation.json',dict(protocol=protocol,files=files))
            pending = backup.with_suffix('.partial')
            with ZipFile(pending,'w',ZIP_DEFLATED) as z:
                for name in (*files,'confirmation.json'):z.write(output/name,name)
            verify(pending,protocol)
            wanted = digest(pending)
            os.replace(pending,backup)
            if digest(backup)!=wanted:raise OSError('Durable checkpoint hash failed')
            log = report['epochs'][-1]
            print(method,'epoch',epoch,'saved and verified;',round(log['training_seconds'],1),'training seconds',
                  ('validation NDCG@20 '+str(log['validation']['ndcg@20'])) if 'validation' in log else '',flush=True)
            if report['status']=='completed':break
        return report


def finalize(root, backups, destination, package_hash):
    root, backups, destination = Path(root),Path(backups),Path(destination)
    if destination.exists():
        with ZipFile(destination) as z:
            if z.testzip():raise ValueError('Existing result CRC failed')
            summary=json.loads(z.read('summary.json'))
            if summary['package_sha256']!=package_hash:raise ValueError('Existing result belongs to another input')
        return destination
    data,_=read_arrays(root/'outputs/track_b/ciao/common')
    arrays,split=read_arrays(root/f'outputs/track_b/ciao/seed_{SEED}')
    memory=training_memory(data,arrays)
    tests={}
    selected={}
    states={}
    for method in METHODS:
        with ZipFile(backups/(method+'.zip')) as z:
            job=json.loads(z.read('confirmation.json'))
            expected=job['protocol']
            if expected['package_sha256']!=package_hash or expected['split_id']!=split['artifact_id'] or expected['diagnostic']:
                raise ValueError('Final checkpoint protocol differs')
            report=verify(backups/(method+'.zip'),expected)
            if report['status']!='completed':raise ValueError('Finish both methods before final test')
            state=torch.load(io.BytesIO(z.read('last.pt')),map_location='cpu',weights_only=False)
        states[method]=(report,state)
    # Finish the complete preflight before accessing ANY test scores.
    for method in METHODS:
        report,state=states[method]
        settings=pilot.SETTINGS[method]
        pairs=data['pairs'][arrays['train']]
        if method=='lightgcn':
            model=LightGCN(len(data['user_ids']),len(data['item_ids']),pairs,8,3)
        else:
            rows=arrays['train']; pairs=data['pairs'][rows[data['ratings'][rows]>3]]
            model=DiffNetPlusPlus(len(data['user_ids']),len(data['item_ids']),pairs,data['edges'],8,2)
        model.load_state_dict(state['best']['model'])
        model=model.to('cuda')
        val=evaluate(model,data,arrays,'test',memory)
        tests[method]=val
        selected[method]=dict(epoch=report['selected_epoch'],checkpoint_sha256=digest(backups/(method+'.zip')))
        print(method,'fixed test NDCG@20',val['metrics']['ndcg@20'],flush=True)
    scores={'lightgcn':tests['lightgcn']['metrics'], 'diffnetpp':tests['diffnetpp']['metrics']}
    for arm,val in tests['diffnetpp']['friend_variants'].items():scores[arm]=val['metrics']
    summary=dict(study='diffnet_item_memory_confirmation_v3',seed=SEED,partition='test',
        package_sha256=package_hash,selected=selected,metrics=scores,
        qualification='One prospectively fixed new split of the same Ciao data; not independent new data. Focused confirmation against two strong baselines; other original comparisons remain development evidence.',
        overall_superiority_established=False)
    pending=destination.with_suffix('.partial')
    with ZipFile(pending,'w',ZIP_DEFLATED) as z:
        z.writestr('summary.json',json.dumps(summary,indent=2))
        for method in METHODS:
            z.writestr(method+'_test.json',json.dumps(tests[method],separators=(',',':')))
            z.write(backups/(method+'.zip'),method+'.zip')
        z.write(root/'fresh_confirmation_manifest.json','fresh_confirmation_manifest.json')
    with ZipFile(pending) as z:
        if z.testzip():raise ValueError('Final result CRC failed')
    os.replace(pending,destination)
    return destination


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=METHODS)
    p.add_argument('--backup-root',type=Path,required=True);p.add_argument('--package-sha256',required=True)
    p.add_argument('--finalize',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();root=Path.cwd()
    torch.set_num_threads(4)
    if a.finalize:
        print(finalize(root,a.backup_root,a.output,a.package_sha256))
    else:
        train(root,a.backup_root/(a.method+'.zip'),a.method,a.package_sha256)
