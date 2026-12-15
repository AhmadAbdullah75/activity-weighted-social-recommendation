"""Audit the completed fresh PDDSR run and join the full ranking benchmark."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import yaml
from pddsr_reproduction.utils.io import identity
from pddsr_track_b.data import read_arrays,verify_partition
from verify_diffnet_confirmation_download import oracle

ROOT=Path(__file__).resolve().parents[1]
EXPECTED='abaf3a60150b9a26312482c46c53569113922ff4bb8a22539a9c5b4c2ac98839'
PACKAGE='15ab9012c059b7b48fad9e3c74068d07948d53401acc89395188cd14314a1260'
PARENT='f6d9d0e7b3b458b0b1d296e89c692ab4bf2d0b952a43bf8eeae884cc9a1f3b35'


def audit(path):
    path=Path(path);assert sha256(path.read_bytes()).hexdigest()==EXPECTED
    package=ROOT/'outputs/track_b/cloud/pddsr_fresh_remaining_comparisons_v1.zip'
    assert sha256(package.read_bytes()).hexdigest()==PACKAGE
    with ZipFile(package) as p:
        assert p.testzip() is None
        frozen=json.loads(p.read('completion_manifest.json'))
        assert all(sha256(p.read(n)).hexdigest()==h for n,h in frozen['files'].items())
        prior=json.loads(p.read('confirmed_v3_summary.json'))
        config=yaml.safe_load(p.read('configs/ciao.yaml'));config.update(training_seed=271828,split_seed=271828)
    data,common=read_arrays(ROOT/'outputs/track_b/ciao/common')
    arrays,split=read_arrays(ROOT/'outputs/track_b/ciao/seed_271828');verify_partition(data,arrays)
    source_id=identity({n:h for n,h in frozen['files'].items() if n.startswith(('src/pddsr_track_b/','src/pddsr_reproduction/')) and n.endswith('.py')})
    with ZipFile(path) as outer:
        assert outer.testzip() is None
        assert set(outer.namelist())=={'summary.json','completion_manifest.json','pddsr_base.zip','pddsr_base_test.json'}
        assert json.loads(outer.read('completion_manifest.json'))==frozen
        summary=json.loads(outer.read('summary.json'))
        assert (summary['study'],summary['seed'],summary['group'],summary['partition'],summary['package_sha256'])==('fresh_benchmark_completion_v1',271828,'basepaper','test',PACKAGE)
        assert summary['parent_result_sha256']==PARENT
        assert summary['frozen_proposed_metrics']==prior['metrics']['activity_weighted_friend_memory']
        checkpoint_raw=outer.read('pddsr_base.zip')
        assert sha256(checkpoint_raw).hexdigest()==summary['selected']['pddsr_base']['archive_sha256']
        with ZipFile(BytesIO(checkpoint_raw)) as z:
            assert z.testzip() is None
            assert set(z.namelist())=={'last.pt','best.pt','selected_validation.json','report.json'}
            report=json.loads(z.read('report.json'))
            expected=dict(seed=271828,variant='base',strength=1.,floor=0,cap=100,
                validation_every=5,patience=4,diagnostic=False,device='cuda',package_sha256=PACKAGE,
                split_id=split['artifact_id'],partition='validation',selection='full validation NDCG@20; exact ties retain earlier epoch')
            assert report['protocol']==expected and report['status']=='completed'
            assert set(report['files'])=={'last.pt','best.pt','selected_validation.json'}
            assert all(sha256(z.read(n)).hexdigest()==h for n,h in report['files'].items())
            logs=report['epochs'];last=len(logs)
            assert [r['epoch'] for r in logs]==list(range(1,last+1)) and report['completed_epochs']==last==75
            assert all(r['steps']==218 and math.isfinite(r['loss_sum']) for r in logs)
            checks=[r for r in logs if 'validation' in r]
            assert [r['epoch'] for r in checks]==list(range(5,76,5))
            best=None;stale=0
            for row in checks:
                if best is None or row['validation']['ndcg@20']>best['validation']['ndcg@20']:best=row;stale=0
                else:stale+=1
                if stale>=4:assert row['epoch']==last
            assert stale==report['stale']==4 and report['stop_reason']=='patience'
            assert best['epoch']==report['selected_epoch']==summary['selected']['pddsr_base']['epoch']==55
            assert best['validation']['ndcg@20']==report['selected_ndcg20']
            last_state=torch.load(BytesIO(z.read('last.pt')),weights_only=False,map_location='cpu')
            best_state=torch.load(BytesIO(z.read('best.pt')),weights_only=False,map_location='cpu')
            assert last_state['epoch']==75 and best_state['epoch']==55 and last_state['logs']==logs
            assert last_state['binding']==best_state['binding']
            binding=last_state['binding']
            assert binding['source_id']==source_id and binding['config']==config
            assert binding['common_id']==common['artifact_id'] and binding['split_id']==split['artifact_id']
            assert (binding['python'],binding['torch'],binding['numpy'],binding['gpu'])==('3.12.13','2.11.0+cu128','2.0.2','Tesla T4')
            assert binding['validation_users']==arrays['validation_users'].tolist() and binding['diagnostic_steps'] is None
            assert all(int(s['step'])==75*218 for s in last_state['optimizer']['state'].values())
            assert all(torch.isfinite(v).all() for state in (last_state,best_state) for v in state['model'].values())
            assert all(np.asarray(state['retained']).shape==(len(data['edges']),) for state in (last_state,best_state))
            assert all(name in last_state for name in ('numpy_rng','python_rng','torch_rng','cuda_rng','smooth'))
            validation=json.loads(z.read('selected_validation.json'))
            calculated=oracle(validation['per_user'],data,arrays,'validation')
            assert all(abs(calculated[k]-v)<1e-12 for k,v in validation['metrics'].items())
            assert validation['metrics']==best['validation']
        test=json.loads(outer.read('pddsr_base_test.json'))
        assert test['partition']=='test' and test['population']=='full'
        assert test['evaluated_users']==test['eligible_users']==len(arrays['test_users'])==6330
        calculated=oracle(test['per_user'],data,arrays,'test')
        assert all(abs(calculated[k]-v)<1e-12 for k,v in test['metrics'].items())
        assert test['metrics']==summary['metrics']['pddsr_base']
    transfer=ROOT/'project_archive/track_b/revision_v3/basepaper_transfers/epoch46_e6249b9870de/basepaper_transfer_e6249b9870de.zip'
    assert sha256(transfer.read_bytes()).hexdigest()=='e6249b9870de42a468501f2276136b0d9dc303e3b6e38b9987f9f887024ae8f4'
    with ZipFile(transfer) as envelope:
        with ZipFile(BytesIO(envelope.read('pddsr_base.zip'))) as z:previous=json.loads(z.read('report.json'))
    assert logs[:46]==previous['epochs']
    proposed=prior['metrics']['activity_weighted_friend_memory']
    gains={key:100*(proposed[key]/value-1) for key,value in test['metrics'].items()}
    return dict(status='passed',result_sha256=EXPECTED,input_sha256=PACKAGE,parent_result_sha256=PARENT,
        seed=271828,partition='test',test_users=6330,completed_epochs=75,selected_epoch=55,
        stop_reason='four consecutive validation checks without improvement',optimizer_steps=75*218,
        original_46_epoch_prefix_preserved=True,test_recommendation_entries_verified=6330*20,
        selected_validation_recommendation_entries_verified=5739*20,
        basepaper_metrics=test['metrics'],native_rating_metrics=test['ratings'],proposed=proposed,
        proposed_relative_ranking_gains_over_basepaper_percent=gains,
        proposed_higher_on_all_eight_ranking_metrics_than_pddsr_reconstruction=all(value>0 for value in gains.values()),
        training_seconds=sum(r['train_seconds'] for r in logs),validation_seconds=sum(r['validation_seconds'] for r in checks),
        qualification='One fixed cleaned-Ciao split. PDDSR is the documented reconstruction with unresolved author implementation details; the proposal is a ranking method, not a calibrated rating predictor.',
        overall_project_complete=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();result=audit(args.archive)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
