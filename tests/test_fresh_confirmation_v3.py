"""Exercise real small-graph training, restart recovery and heldout isolation."""
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from pddsr_revision.confirmation_v3 import SEED, train, training_memory, top20, evaluate
from pddsr_comparisons.diffnetpp import DiffNetPlusPlus
from pddsr_track_b.data import read_arrays, seed_data, write_arrays
from test_track_b_retrained_controls import toy_project


def project(root):
    toy_project(root)
    data, common = read_arrays(root/'outputs/track_b/ciao/common')
    arrays,_ = seed_data(data,SEED)
    write_arrays(root/f'outputs/track_b/ciao/seed_{SEED}',arrays,
        dict(seed=SEED,common_id=common['artifact_id']))
    return data, arrays


@pytest.mark.parametrize('method',['lightgcn','diffnetpp'])
def test_checkpoint_resume_and_binding(tmp_path,method):
    project(tmp_path)
    options=dict(method=method,package_hash='fixture',device='cpu',cap=2,cadence=1,patience=4,diagnostic=True)
    a,b=tmp_path/'a.zip',tmp_path/'b.zip'
    train(tmp_path,a,target=2,**options)
    train(tmp_path,b,target=1,**options)
    result=train(tmp_path,b,target=2,**options)
    assert result['status']=='completed'
    with ZipFile(a) as za, ZipFile(b) as zb:
        sa=torch.load(BytesIO(za.read('last.pt')),weights_only=False,map_location='cpu')
        sb=torch.load(BytesIO(zb.read('last.pt')),weights_only=False,map_location='cpu')
    for name,value in sa['model'].items():assert torch.equal(value,sb['model'][name]),name
    bad=dict(options,package_hash='different')
    with pytest.raises(ValueError,match='protocol'):train(tmp_path,b,target=2,**bad)


def test_memory_ignores_heldout_ratings_and_stable_ties(tmp_path):
    data,arrays=project(tmp_path)
    first=training_memory(data,arrays)
    other={k:v.copy() for k,v in data.items()}
    other['ratings'][np.r_[arrays['validation'],arrays['test']]]=0
    second=training_memory(other,arrays)
    for user in first:
        for a,b in zip(first[user],second[user]):np.testing.assert_array_equal(a,b)
    ids=np.arange(30)[::-1]
    np.testing.assert_array_equal(ids[top20(np.ones(30),ids)],np.arange(20))
    model=DiffNetPlusPlus(len(data['user_ids']),len(data['item_ids']),data['pairs'][arrays['train']],data['edges'],8,2)
    result=evaluate(model,data,arrays,'validation',first)
    assert result['population']=='full'
    assert set(result['friend_variants'])=={'uniform_friend_memory','activity_weighted_friend_memory'}


def test_finalizer_checks_both_completed_before_any_test_scoring(tmp_path,monkeypatch):
    import pddsr_revision.confirmation_v3 as module
    project(tmp_path)
    backups=tmp_path/'backups'
    train(tmp_path,backups/'lightgcn.zip','lightgcn','fixture',device='cpu',target=100)
    train(tmp_path,backups/'diffnetpp.zip','diffnetpp','fixture',device='cpu',target=1)
    def forbidden(*args,**kwargs):raise AssertionError('Test scoring started before both models finished')
    monkeypatch.setattr(module,'evaluate',forbidden)
    with pytest.raises(ValueError,match='Finish both'):
        module.finalize(tmp_path,backups,tmp_path/'final.zip','fixture')
