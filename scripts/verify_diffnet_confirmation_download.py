"""Audit the frozen V3 fresh-split result and independently reduce ranked IDs."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import torch

from pddsr_track_b.data import read_arrays, verify_partition
from pddsr_reproduction.utils.io import identity

EXPECTED='f6d9d0e7b3b458b0b1d296e89c692ab4bf2d0b952a43bf8eeae884cc9a1f3b35'
PACKAGE='34d281f80a905114a3a17131e22f1613ba0a7fc3ef545a6e993450f363eba45d'
ROOT=Path(__file__).resolve().parents[1]


def oracle(rows,data,arrays,partition):
    targets,known={},{}
    pairs=data['pairs'];catalogue=set(map(int,arrays['catalogue']))
    for u,i in pairs[arrays[partition+'_targets']]:targets.setdefault(int(u),set()).add(int(i))
    for u,i in pairs:known.setdefault(int(u),set()).add(int(i))
    assert [r['user'] for r in rows]==arrays[partition+'_users'].tolist()
    for row in rows:
        u=row['user'];target=targets[u];ranked=row['ranked_items']
        assert len(ranked)==len(set(ranked))==20
        assert set(ranked)<=catalogue and not(set(ranked)&(known[u]-target))
        assert row['targets']==len(target)
        assert row['candidates']==len(catalogue)-len(known[u]&catalogue)+len(target)
        for k in (10,20):
            ap,dcg,hits=0.,0.,0
            for position,item in enumerate(ranked[:k],1):
                hit=int(item in target);hits+=hit
                ap+=hit*hits/position;dcg+=hit/math.log2(position+1)
            n=min(k,len(target))
            expected={f'recall@{k}':hits/len(target),f'precision@{k}':hits/k,
                      f'map@{k}':ap/n,f'ndcg@{k}':dcg/sum(1/math.log2(j+1) for j in range(1,n+1))}
            assert all(abs(row[key]-value)<1e-12 for key,value in expected.items())
    return {key:mean(row[key] for row in rows) for key in rows[0] if '@' in key}


def audit(path):
    path=Path(path);assert sha256(path.read_bytes()).hexdigest()==EXPECTED
    package=ROOT/'outputs/track_b/cloud/pddsr_diffnet_memory_confirmation_v3.zip'
    assert sha256(package.read_bytes()).hexdigest()==PACKAGE
    with ZipFile(package) as p:
        frozen=json.loads(p.read('fresh_confirmation_manifest.json'))
        assert p.testzip() is None
        assert all(sha256(p.read(n)).hexdigest()==h for n,h in frozen['files'].items())
    data,common=read_arrays(ROOT/'outputs/track_b/ciao/common')
    arrays,split=read_arrays(ROOT/'outputs/track_b/ciao/seed_271828');verify_partition(data,arrays)
    shared=identity({n:h for n,h in frozen['files'].items() if n.startswith(('src/pddsr_track_b/','src/pddsr_reproduction/')) and n.endswith('.py')})
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={'summary.json','lightgcn.zip','diffnetpp.zip','lightgcn_test.json','diffnetpp_test.json','fresh_confirmation_manifest.json'}
        assert json.loads(z.read('fresh_confirmation_manifest.json'))==frozen
        summary=json.loads(z.read('summary.json'))
        assert (summary['study'],summary['seed'],summary['partition'],summary['package_sha256'])==('diffnet_item_memory_confirmation_v3',271828,'test',PACKAGE)
        records={};exports={};verified_items=0
        for method in ('lightgcn','diffnetpp'):
            raw=z.read(method+'.zip')
            assert sha256(raw).hexdigest()==summary['selected'][method]['checkpoint_sha256']
            with ZipFile(BytesIO(raw)) as inner:
                assert inner.testzip() is None
                assert set(inner.namelist())=={'last.pt','report.json','selected_validation.json','confirmation.json'}
                job=json.loads(inner.read('confirmation.json'));report=json.loads(inner.read('report.json'))
                assert all(sha256(inner.read(n)).hexdigest()==h for n,h in job['files'].items())
                expected=dict(study='diffnet_item_memory_confirmation_v3',method=method,seed=271828,
                    cap=100,cadence=5,patience=4,package_sha256=PACKAGE,
                    worker_sha256=frozen['files']['src/pddsr_revision/confirmation_v3.py'],split_id=split['artifact_id'],
                    diagnostic=False,device='cuda',bonus_strength=2.0,bonus_backbone='diffnetpp',
                    selection='base validation NDCG@20; reuse identical selected DiffNet++ weights for both friend bonuses')
                assert job['protocol']==expected
                binding=report['binding']
                assert binding['data']==common['artifact_id'] and binding['split']==split['artifact_id']
                assert binding['shared_source']==shared and binding['method']==method
                assert binding['code']==identity({name:frozen['files']['src/pddsr_comparisons/'+name] for name in ('pilot.py',method+'.py')})
                assert (binding['python'],binding['torch'],binding['numpy'],binding['gpu'])==('3.12.13','2.11.0+cu128','2.0.2','Tesla T4')
                assert report['status']=='completed'
                logs=report['epochs'];last=len(logs)
                assert last==report['completed_epochs'] and [r['epoch'] for r in logs]==list(range(1,last+1))
                training_rows=arrays['train']
                if method=='diffnetpp':training_rows=training_rows[data['ratings'][training_rows]>3]
                assert all(r['examples']==len(training_rows) and r['sampled_negatives']==len(training_rows) for r in logs)
                checks=[r for r in logs if 'validation' in r]
                assert [r['epoch'] for r in checks]==list(range(5,last+1,5))
                best=None;stale=0
                for check in checks:
                    assert check['validation_users']==check['eligible_users']==len(arrays['validation_users'])
                    if best is None or check['validation']['ndcg@20']>best['validation']['ndcg@20']:best=check;stale=0
                    else:stale+=1
                    if stale>=4:assert check['epoch']==last
                assert report['selected_epoch']==summary['selected'][method]['epoch']==best['epoch']
                assert report['selected_ndcg20']==best['validation']['ndcg@20']
                assert (last==100 and report['stop_reason']=='epoch_cap') or (stale==4 and report['stop_reason']=='patience')
                assert sha256(inner.read('last.pt')).hexdigest()==report['checkpoint_sha256']
                state=torch.load(BytesIO(inner.read('last.pt')),weights_only=False,map_location='cpu')
                assert state['binding']==binding and state['epoch']==last and state['best']['epoch']==best['epoch']
                assert all(torch.isfinite(v).all() for group in (state['model'],state['best']['model']) for v in group.values())
                expected_steps=last*math.ceil(len(training_rows)/binding['settings']['batch_size'])
                assert all(int(s['step'])==expected_steps for s in state['optimizer']['state'].values())
                validation=json.loads(inner.read('selected_validation.json'))
                assert validation==state['best']['validation']
                val_metrics=oracle(validation['per_user'],data,arrays,'validation')
                assert all(abs(val_metrics[k]-v)<1e-12 for k,v in validation['metrics'].items())
            test=json.loads(z.read(method+'_test.json'))
            reports={method:test}
            if method=='diffnetpp':reports.update(test['friend_variants'])
            for arm,record in reports.items():
                assert record['partition']=='test' and record['population']=='full'
                assert record['evaluated_users']==record['eligible_users']==len(arrays['test_users'])==6330
                computed=oracle(record['per_user'],data,arrays,'test')
                assert all(abs(computed[k]-v)<1e-12 for k,v in record['metrics'].items())
                assert record['metrics']==summary['metrics'][arm]
                exports[arm]=record['per_user'];verified_items+=20*len(record['per_user'])
            records[method]=dict(completed_epochs=last,selected_epoch=best['epoch'],
                train_examples_per_epoch=len(training_rows),optimizer_steps=expected_steps,
                training_seconds=sum(r['training_seconds'] for r in logs),validation_seconds=sum(r['validation_seconds'] for r in checks))
    proposed=summary['metrics']['activity_weighted_friend_memory']
    gains={method:{k:100*(proposed[k]/v-1) for k,v in summary['metrics'][method].items()} for method in ('lightgcn','diffnetpp','uniform_friend_memory')}
    paired={}
    for method in ('lightgcn','diffnetpp','uniform_friend_memory'):
        differences=np.array([a['ndcg@20']-b['ndcg@20'] for a,b in zip(exports['activity_weighted_friend_memory'],exports[method])])
        paired[method]=dict(improved=int((differences>1e-12).sum()),declined=int((differences < -1e-12).sum()),tied=int((abs(differences)<=1e-12).sum()),mean_difference=float(differences.mean()))
    return dict(status='passed',result_sha256=EXPECTED,input_sha256=PACKAGE,seed=271828,partition='test',test_users=6330,
        recommendation_entries_verified=verified_items,training=records,metrics=summary['metrics'],relative_gains_percent=gains,
        higher_on_all_eight_ranking_metrics_than_both_confirmed_baselines=all(v>0 for m in ('lightgcn','diffnetpp') for v in gains[m].values()),
        paired_ndcg20=paired,scope='Single fixed new split of Ciao; both strong baselines confirmed. Six-baseline fresh-split and independent-data superiority are not established.',
        overall_superiority_established=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();result=audit(args.archive)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
