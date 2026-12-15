"""Complete the fixed fresh-split benchmark without changing the proposal."""
import argparse
import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import FunctionType
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from pddsr_comparisons import pilot
from pddsr_reproduction.utils.io import digest, write_json
from pddsr_track_b.data import read_arrays
from pddsr_track_b.ranking import full_ranking
from pddsr_revision.confirmation_v3 import verify as verify_comparator

SEED=271828
COMPARATORS=('svdpp','neumf','trustmf','graphrec')
GROUPS={'baselines':COMPARATORS,'basepaper':('pddsr_base',)}


def clone(function, **overrides):
    copied=FunctionType(function.__code__,dict(function.__globals__,**overrides),
        function.__name__,function.__defaults__,function.__closure__)
    copied.__kwdefaults__=copy.copy(function.__kwdefaults__)
    return copied


@torch.no_grad()
def comparator_evaluation(model,data,arrays,device,settings,users=None,partition='validation'):
    # Reuse the original scorer; export recommendations and route the requested
    # partition explicitly. Rating evaluation follows the same requested rows.
    def ranking(d,a,ignored_partition,score,**kwargs):
        return full_ranking(d,a,partition,score,include_ranked=True,**kwargs)
    original=pilot.evaluate.__wrapped__
    evaluate=clone(original,full_ranking=ranking)
    view=dict(arrays,validation=arrays[partition])
    return evaluate(model,data,view,device,settings,users)


def train_comparator(root,backup,method,package_hash,*,device='cuda',cap=100,target=100,
                     cadence=5,patience=4,diagnostic=False):
    root,backup=Path(root).resolve(),Path(backup).resolve()
    if method not in COMPARATORS or not 1<=target<=cap or (diagnostic and device!='cpu'):
        raise ValueError('Invalid comparator request')
    if not diagnostic and (cap,cadence,patience)!=(100,5,4):raise ValueError('Frozen schedule differs')
    _,split=read_arrays(root/f'outputs/track_b/ciao/seed_{SEED}')
    protocol=dict(study='fresh_benchmark_completion_v1',method=method,seed=SEED,cap=cap,
        cadence=cadence,patience=patience,package_sha256=package_hash,worker_sha256=digest(Path(__file__)),
        split_id=split['artifact_id'],diagnostic=diagnostic,device=device,
        selection='original full validation NDCG@20; exact ties retain earlier')
    worker=clone(pilot.run,SEEDS=(SEED,),evaluate=comparator_evaluation)
    backup.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='fresh-remaining-',dir=os.environ.get('PDDSR_WORK')) as temporary:
        output=Path(temporary);start=0
        if backup.exists():
            prior=verify_comparator(backup,protocol)
            if prior['status']=='completed':
                print(method,'already completed',flush=True);return prior
            start=prior['completed_epochs']
            with ZipFile(backup) as z:
                for name in ('last.pt','report.json','selected_validation.json'):(output/name).write_bytes(z.read(name))
        print(method,'starting after epoch',start,flush=True)
        for epoch in range(start+1,target+1):
            with redirect_stdout(io.StringIO()):
                worker(root,output,SEED,device,epoch,cap,method=method,diagnostic=diagnostic,
                    validation_every=cadence,patience=patience)
            report=json.loads((output/'report.json').read_text())
            files={name:digest(output/name) for name in ('last.pt','report.json','selected_validation.json')}
            write_json(output/'confirmation.json',dict(protocol=protocol,files=files))
            pending=backup.with_suffix('.partial')
            with ZipFile(pending,'w',ZIP_DEFLATED) as z:
                for name in (*files,'confirmation.json'):z.write(output/name,name)
            verify_comparator(pending,protocol);wanted=digest(pending);os.replace(pending,backup)
            if digest(backup)!=wanted:raise OSError('Persistent checkpoint hash differs')
            print(method,'epoch',epoch,'saved and verified;',report['status'],flush=True)
            if report['status']=='completed':break
        return report


def train_basepaper(root,backup,package_hash,*,device='cuda',cap=100,target=100,
                    cadence=5,patience=4,diagnostic=False):
    import importlib
    import track_b_train_pddsr as training
    profile=importlib.import_module('pddsr_track_b.profile')
    def ranking(*args,**kwargs):return full_ranking(*args,include_ranked=True,**kwargs)
    validate=clone(profile.validate,full_ranking=ranking)
    adapted_profile=clone(profile.profile,validate=validate)
    runner=clone(training.run,SEEDS=(SEED,),profile=adapted_profile)
    if not diagnostic and (cap,cadence,patience)!=(100,5,4):raise ValueError('Frozen schedule differs')
    return runner(Path(root),Path(backup),seed=SEED,variant='base',device=device,package_hash=package_hash,
        cap=cap,cadence=cadence,patience=patience,target=target,diagnostic=diagnostic,deterministic=False)


@torch.no_grad()
def basepaper_test(root,data,arrays,state,device):
    from track_b_final_test import make_model,scoring
    from pddsr_track_b.profile import rating_errors
    model,graph=make_model('base',data,arrays,state['binding'],device)
    model.load_state_dict(state['model']);model.eval()
    score=scoring(model,graph,state,data,state['binding']['settings'],device)
    def ranking(user,ids):return score(np.full(len(ids),user,dtype=np.int64),ids)
    result=full_ranking(data,arrays,'test',ranking,include_ranked=True)
    pairs=data['pairs'][arrays['test']]
    predictions=np.concatenate([score(batch[:,0],batch[:,1]) for batch in np.array_split(pairs,max(1,(len(pairs)+4095)//4096))])
    result['ratings']=rating_errors(data['ratings'][arrays['test']],predictions,pairs[:,0])
    result['rating_pairs']=len(pairs)
    return result


def preflight(root,backups,group,package_hash):
    """Validate EVERY required checkpoint before any test inference begins."""
    import track_b_train_pddsr as pddsr_training
    _,split=read_arrays(Path(root)/f'outputs/track_b/ciao/seed_{SEED}')
    states={}
    for method in GROUPS[group]:
        path=Path(backups)/(method+'.zip')
        with ZipFile(path) as z:
            if method=='pddsr_base':
                report=json.loads(z.read('report.json'));protocol=report['protocol']
                if (protocol['seed'],protocol['variant'],protocol['package_sha256'],protocol['split_id'],protocol['diagnostic'])!=(SEED,'base',package_hash,split['artifact_id'],False):
                    raise ValueError('Base-paper checkpoint identity differs')
                report=pddsr_training.verify(path,protocol)
                if report['status']!='completed':raise ValueError('Complete all methods before test scoring')
                state=torch.load(io.BytesIO(z.read('best.pt')),weights_only=False,map_location='cpu')
            else:
                protocol=json.loads(z.read('confirmation.json'))['protocol']
                if (protocol['method'],protocol['seed'],protocol['package_sha256'],protocol['split_id'],protocol['diagnostic'],protocol['worker_sha256'])!=(method,SEED,package_hash,split['artifact_id'],False,digest(Path(__file__))):
                    raise ValueError('Comparator checkpoint identity differs')
                report=verify_comparator(path,protocol)
                if report['status']!='completed':raise ValueError('Complete all methods before test scoring')
                last=torch.load(io.BytesIO(z.read('last.pt')),weights_only=False,map_location='cpu')
                state=dict(binding=last['binding'],epoch=last['best']['epoch'],model=last['best']['model'])
            if state['epoch']!=report['selected_epoch']:raise ValueError('Selected epoch differs')
            states[method]=(report,state)
    return states


def finalize(root,backups,group,destination,package_hash,device='cuda'):
    from track_b_final_test import make_model
    root,backups,destination=Path(root),Path(backups),Path(destination)
    if destination.exists():
        with ZipFile(destination) as z:
            if z.testzip():raise ValueError('Existing result CRC failed')
            prior=json.loads(z.read('summary.json'))
            if (prior['package_sha256'],prior['group'])!=(package_hash,group):raise ValueError('Existing export identity differs')
        return destination
    states=preflight(root,backups,group,package_hash)
    data,_=read_arrays(root/'outputs/track_b/ciao/common')
    arrays,_=read_arrays(root/f'outputs/track_b/ciao/seed_{SEED}')
    tests={};selected={}
    for method,(report,state) in states.items():
        print('Fixed test evaluation:',method,flush=True)
        if method=='pddsr_base':
            result=basepaper_test(root,data,arrays,state,torch.device(device))
        else:
            model,_=make_model(method,data,arrays,state['binding'],torch.device(device))
            model.load_state_dict(state['model'])
            result=comparator_evaluation(model,data,arrays,torch.device(device),state['binding']['settings'],partition='test')
        tests[method]=result
        selected[method]=dict(epoch=report['selected_epoch'],archive_sha256=digest(backups/(method+'.zip')))
        print(method,'test NDCG@20',result['metrics']['ndcg@20'],flush=True)
    prior=json.loads((root/'confirmed_v3_summary.json').read_text())
    summary=dict(study='fresh_benchmark_completion_v1',seed=SEED,group=group,partition='test',
        package_sha256=package_hash,selected=selected,metrics={m:r['metrics'] for m,r in tests.items()},
        frozen_proposed_metrics=prior['metrics']['activity_weighted_friend_memory'],
        parent_result_sha256='f6d9d0e7b3b458b0b1d296e89c692ab4bf2d0b952a43bf8eeae884cc9a1f3b35',
        qualification='Benchmark completion after two-baseline test inspection; no changes to the fixed proposal or original comparator settings. One Ciao split. PDDSR is the documented reconstruction, not verified author code.',
        overall_superiority_established=False)
    pending=destination.with_suffix('.partial')
    with ZipFile(pending,'w',ZIP_DEFLATED) as z:
        z.writestr('summary.json',json.dumps(summary,indent=2))
        z.write(root/'completion_manifest.json','completion_manifest.json')
        for method,result in tests.items():
            z.writestr(method+'_test.json',json.dumps(result,separators=(',',':')))
            z.write(backups/(method+'.zip'),method+'.zip')
    with ZipFile(pending) as z:
        if z.testzip():raise ValueError('Final export CRC failed')
    os.replace(pending,destination)
    return destination


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',choices=(*COMPARATORS,'pddsr_base'))
    p.add_argument('--group',choices=GROUPS);p.add_argument('--backup-root',type=Path,required=True)
    p.add_argument('--package-sha256',required=True);p.add_argument('--finalize',action='store_true');p.add_argument('--output',type=Path)
    args=p.parse_args();torch.set_num_threads(4);root=Path.cwd()
    if args.finalize:print(finalize(root,args.backup_root,args.group,args.output,args.package_sha256))
    elif args.method=='pddsr_base':train_basepaper(root,args.backup_root/'pddsr_base.zip',args.package_sha256)
    else:train_comparator(root,args.backup_root/(args.method+'.zip'),args.method,args.package_sha256)
