"""Real small-graph recovery for every missing method and partition routing."""
from io import BytesIO
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
from pddsr_revision.completion import train_comparator,train_basepaper,comparator_evaluation,finalize,GROUPS
from pddsr_comparisons.neumf import NeuMF
from pddsr_comparisons import pilot
from test_fresh_confirmation_v3 import project


def state(path):
    with ZipFile(path) as z:return torch.load(BytesIO(z.read('last.pt')),weights_only=False,map_location='cpu')


@pytest.mark.parametrize('method',['svdpp','neumf','trustmf','graphrec','pddsr_base'])
def test_actual_epoch_resume_and_wrong_input_rejection(tmp_path,method):
    project(tmp_path)
    a,b=tmp_path/'a.zip',tmp_path/'b.zip'
    options=dict(device='cpu',cap=2,cadence=1,patience=4,diagnostic=True)
    if method=='pddsr_base':
        run=lambda path,target,package='fixture':train_basepaper(tmp_path,path,package,target=target,**options)
    else:
        run=lambda path,target,package='fixture':train_comparator(tmp_path,path,method,package,target=target,**options)
    run(a,2);run(b,1);result=run(b,2)
    assert result['status']=='completed'
    first,second=state(a),state(b)
    for name,value in first['model'].items():assert torch.equal(value,second['model'][name]),name
    with pytest.raises(ValueError,match='protocol'):run(b,2,'different-package')
    with ZipFile(b) as z:
        val=json.loads(z.read('selected_validation.json'))
        assert val['partition']=='validation' and all('ranked_items' in r for r in val['per_user'])


def test_evaluation_routes_only_to_requested_partition(tmp_path):
    data,arrays=project(tmp_path)
    model=NeuMF(len(data['user_ids']),len(data['item_ids']),8)
    result=comparator_evaluation(model,data,arrays,torch.device('cpu'),pilot.SETTINGS['neumf'],partition='test')
    assert result['partition']=='test' and result['population']=='full'
    assert [r['user'] for r in result['per_user']]==arrays['test_users'].tolist()
    # Each emitted rank must mask validation pairs and keep this test's targets.
    known={}
    targets={}
    for u,i in data['pairs']:known.setdefault(int(u),set()).add(int(i))
    for u,i in data['pairs'][arrays['test_targets']]:targets.setdefault(int(u),set()).add(int(i))
    for row in result['per_user']:
        u=row['user'];assert not(set(row['ranked_items'])&(known[u]-targets[u]))


@pytest.mark.parametrize('group',['baselines','basepaper'])
def test_complete_cpu_group_exports_selected_models_and_all_test_users(tmp_path,group):
    data,arrays=project(tmp_path)
    (tmp_path/'confirmed_v3_summary.json').write_text(json.dumps(dict(metrics={'activity_weighted_friend_memory':{'ndcg@20':.5}})))
    (tmp_path/'completion_manifest.json').write_text(json.dumps(dict(fixture=True)))
    backups=tmp_path/'backups'
    for method in GROUPS[group]:
        if method=='pddsr_base':train_basepaper(tmp_path,backups/(method+'.zip'),'fixture',device='cpu')
        else:train_comparator(tmp_path,backups/(method+'.zip'),method,'fixture',device='cpu')
    result=finalize(tmp_path,backups,group,tmp_path/'results.zip','fixture',device='cpu')
    with ZipFile(result) as z:
        summary=json.loads(z.read('summary.json'))
        assert set(summary['metrics'])==set(GROUPS[group])
        for method in GROUPS[group]:
            test=json.loads(z.read(method+'_test.json'))
            assert test['partition']=='test' and test['population']=='full'
            assert test['evaluated_users']==len(arrays['test_users'])
            assert all('ranked_items' in row for row in test['per_user'])
