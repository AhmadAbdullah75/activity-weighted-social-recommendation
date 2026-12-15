"""Audit the four frozen fresh-split baseline exports and join the prior result."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import torch
from pddsr_comparisons.pilot import SETTINGS
from pddsr_reproduction.utils.io import identity
from pddsr_track_b.data import read_arrays,verify_partition
from verify_diffnet_confirmation_download import oracle

ROOT=Path(__file__).resolve().parents[1]
EXPECTED='cc6cb69e3fadbb0ad6bbb9d68eb91fbcef3f2d0e62ce3cbc7e42908f5747a00f'
PACKAGE='15ab9012c059b7b48fad9e3c74068d07948d53401acc89395188cd14314a1260'
PARENT='f6d9d0e7b3b458b0b1d296e89c692ab4bf2d0b952a43bf8eeae884cc9a1f3b35'
METHODS=('svdpp','neumf','trustmf','graphrec')


def audit(path):
    path=Path(path);assert sha256(path.read_bytes()).hexdigest()==EXPECTED
    package=ROOT/'outputs/track_b/cloud/pddsr_fresh_remaining_comparisons_v1.zip'
    assert sha256(package.read_bytes()).hexdigest()==PACKAGE
    with ZipFile(package) as p:
        assert p.testzip() is None
        frozen=json.loads(p.read('completion_manifest.json'))
        assert all(sha256(p.read(n)).hexdigest()==h for n,h in frozen['files'].items())
        frozen_prior=json.loads(p.read('confirmed_v3_summary.json'))
    parent=ROOT/'project_archive/track_b/revision_v3/confirmation_seed271828/friend_confirmation_results.zip'
    assert sha256(parent.read_bytes()).hexdigest()==PARENT
    with ZipFile(parent) as z:prior=json.loads(z.read('summary.json'))
    assert prior==frozen_prior
    data,common=read_arrays(ROOT/'outputs/track_b/ciao/common')
    arrays,split=read_arrays(ROOT/'outputs/track_b/ciao/seed_271828');verify_partition(data,arrays)
    shared=identity({n:h for n,h in frozen['files'].items() if n.startswith(('src/pddsr_track_b/','src/pddsr_reproduction/')) and n.endswith('.py')})
    records={}
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert set(z.namelist())=={'summary.json','completion_manifest.json',*(m+'.zip' for m in METHODS),*(m+'_test.json' for m in METHODS)}
        assert json.loads(z.read('completion_manifest.json'))==frozen
        summary=json.loads(z.read('summary.json'))
        assert (summary['study'],summary['seed'],summary['group'],summary['partition'],summary['package_sha256'])==('fresh_benchmark_completion_v1',271828,'baselines','test',PACKAGE)
        assert summary['parent_result_sha256']==PARENT
        assert summary['frozen_proposed_metrics']==prior['metrics']['activity_weighted_friend_memory']
        for method in METHODS:
            raw=z.read(method+'.zip')
            assert sha256(raw).hexdigest()==summary['selected'][method]['archive_sha256']
            with ZipFile(BytesIO(raw)) as inner:
                assert inner.testzip() is None
                assert set(inner.namelist())=={'last.pt','report.json','selected_validation.json','confirmation.json'}
                job=json.loads(inner.read('confirmation.json'));report=json.loads(inner.read('report.json'))
                assert all(sha256(inner.read(n)).hexdigest()==h for n,h in job['files'].items())
                expected=dict(study='fresh_benchmark_completion_v1',method=method,seed=271828,cap=100,
                    cadence=5,patience=4,package_sha256=PACKAGE,
                    worker_sha256=frozen['files']['src/pddsr_revision/completion.py'],split_id=split['artifact_id'],
                    diagnostic=False,device='cuda',selection='original full validation NDCG@20; exact ties retain earlier')
                assert job['protocol']==expected
                binding=report['binding']
                assert binding['method']==method and binding['data']==common['artifact_id'] and binding['split']==split['artifact_id']
                assert binding['split_seed']==binding['training_seed']==271828 and binding['shared_source']==shared
                assert binding['settings']==SETTINGS[method]
                assert binding['code']==identity({n:frozen['files']['src/pddsr_comparisons/'+n] for n in ('pilot.py',method+'.py')})
                assert (binding['python'],binding['torch'],binding['numpy'],binding['gpu'])==('3.12.13','2.11.0+cu128','2.0.2','Tesla T4')
                assert report['status']=='completed'
                logs=report['epochs'];last=len(logs)
                assert last==report['completed_epochs'] and [r['epoch'] for r in logs]==list(range(1,last+1))
                assert all(r['examples']==len(arrays['train']) for r in logs)
                if method=='neumf':assert all(r['sampled_negatives']==4*len(arrays['train']) for r in logs)
                checks=[r for r in logs if 'validation' in r]
                assert [r['epoch'] for r in checks]==list(range(5,last+1,5))
                best=None;stale=0
                for row in checks:
                    assert row['validation_users']==row['eligible_users']==len(arrays['validation_users'])==5739
                    if best is None or row['validation']['ndcg@20']>best['validation']['ndcg@20']:best=row;stale=0
                    else:stale+=1
                    if stale>=4:assert row['epoch']==last
                assert report['selected_epoch']==summary['selected'][method]['epoch']==best['epoch']
                assert report['selected_ndcg20']==best['validation']['ndcg@20']
                assert (last==100 and report['stop_reason']=='epoch_cap') or (stale==4 and report['stop_reason']=='patience')
                assert sha256(inner.read('last.pt')).hexdigest()==report['checkpoint_sha256']
                state=torch.load(BytesIO(inner.read('last.pt')),weights_only=False,map_location='cpu')
                assert state['binding']==binding and state['epoch']==last and state['best']['epoch']==best['epoch']
                assert state['logs']==logs
                assert all(torch.isfinite(v).all() for group in (state['model'],state['best']['model']) for v in group.values())
                expected_steps=last*math.ceil(len(arrays['train'])/binding['settings']['batch_size'])
                counter_values=[int(s['step']) for s in state['optimizer']['state'].values() if 'step' in s]
                assert all(value==expected_steps for value in counter_values)
                validation=json.loads(inner.read('selected_validation.json'))
                assert validation==state['best']['validation']
                computed=oracle(validation['per_user'],data,arrays,'validation')
                assert all(abs(computed[k]-v)<1e-12 for k,v in validation['metrics'].items())
            test=json.loads(z.read(method+'_test.json'))
            assert test['partition']=='test' and test['population']=='full'
            assert test['evaluated_users']==test['eligible_users']==len(arrays['test_users'])==6330
            computed=oracle(test['per_user'],data,arrays,'test')
            assert all(abs(computed[k]-v)<1e-12 for k,v in test['metrics'].items())
            assert test['metrics']==summary['metrics'][method]
            records[method]=dict(completed_epochs=last,selected_epoch=best['epoch'],expected_optimizer_steps=expected_steps,
                optimizer_counter_verified=bool(counter_values),training_seconds=sum(r['training_seconds'] for r in logs),
                validation_seconds=sum(r['validation_seconds'] for r in checks),rating_prediction=test.get('ratings'))
    combined={m:prior['metrics'][m] for m in ('lightgcn','diffnetpp')}
    combined.update(summary['metrics'])
    proposed=prior['metrics']['activity_weighted_friend_memory']
    gains={method:{key:100*(proposed[key]/value-1) for key,value in metrics.items()} for method,metrics in combined.items()}
    return dict(status='passed',result_sha256=EXPECTED,input_sha256=PACKAGE,parent_result_sha256=PARENT,
        seed=271828,test_users=6330,test_recommendation_entries_verified=4*6330*20,
        selected_validation_recommendation_entries_verified=4*5739*20,training=records,
        all_six_baselines=combined,proposed=proposed,relative_gains_percent=gains,
        proposed_higher_on_all_eight_ranking_metrics_than_all_six_baselines=all(v>0 for m in gains.values() for v in m.values()),
        pending='PDDSR reconstruction completion and same-split test audit',
        scope='Fixed proposed method and original comparator settings. One Ciao split; the four-baseline extension followed inspection of the earlier two-baseline test. No cross-dataset or published-baseline-fidelity claim.',
        overall_project_complete=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('archive',type=Path);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=audit(args.archive)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
