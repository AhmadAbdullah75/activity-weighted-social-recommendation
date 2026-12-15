import copy
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.io import savemat
import torch
import yaml
from pddsr_reproduction.data.prepare import prepare,load_prepared
from pddsr_reproduction.evaluation.candidates import make_candidates
from pddsr_reproduction.evaluation.runner import load_candidates
from pddsr_reproduction.experiments.smoke import tiny_data
from pddsr_reproduction.training import runner


def setup_project(root,dataset):
    data,_ = tiny_data(dataset)
    folder = root/'Dataset'/dataset
    folder.mkdir(parents=True)
    r = data['ratings']
    raw = np.column_stack((r[:,0]+1,r[:,1]+1,np.ones(len(r),dtype=int),r[:,2]))
    if dataset=='ciao': raw=np.column_stack((raw,np.ones(len(r),dtype=int)))
    savemat(folder/'rating.mat',{'rating':raw})
    savemat(folder/'trustnetwork.mat',{'trustnetwork':data['edges']+1})
    prepare(root,dataset)
    prepared,splits,info=load_prepared(root,dataset)
    for partition in ['validation','test']:
        m=make_candidates(root,dataset,prepared,splits,info,partition)
        assert m['excluded_cases']==0
    config=yaml.safe_load((Path(__file__).resolve().parents[1]/f'configs/{dataset}.yaml').read_text())
    config.update(epochs=2,batch_size=1024,cpu_threads=2)
    return config,info


@pytest.mark.parametrize('dataset',['ciao','epinions'])
def test_real_runner_validation_checkpoint_and_compatibility(tmp_path,dataset):
    config,info=setup_project(tmp_path,dataset)
    manifest=runner.train(tmp_path,dataset,config,'cpu','full')
    report=json.loads(manifest.read_text())
    assert report['status']=='completed'
    assert report['selected_epoch'] in [1,2]
    best=manifest.parent/'best.pt'
    output=runner.evaluate_checkpoint(tmp_path,dataset,best,'cpu',partition='validation')
    assert json.loads(output.read_text())['metrics']['ranking_cases']>0
    with pytest.raises(ValueError,match='mismatch'):
        load_candidates(tmp_path,dataset,'validation','other_split')
    wrong=dict(config,dataset='wrong')
    with pytest.raises(ValueError,match='mismatch'):
        runner.train(tmp_path,dataset,wrong)


def test_resume_equivalence_from_completed_epoch(tmp_path,monkeypatch):
    config,_=setup_project(tmp_path,'ciao')
    clean_manifest=runner.train(tmp_path,'ciao',config)
    expected=torch.load(clean_manifest.parent/'last.pt',weights_only=False)
    original=runner.save_checkpoint
    interrupted=[]
    def interrupt_after_epoch_one(path,*args,**kwargs):
        original(path,*args,**kwargs)
        if Path(path).name=='last.pt':
            interrupted.append(Path(path))
            raise KeyboardInterrupt('Simulated interruption after completed checkpoint')
    monkeypatch.setattr(runner,'save_checkpoint',interrupt_after_epoch_one)
    with pytest.raises(KeyboardInterrupt):
        runner.train(tmp_path,'ciao',config)
    monkeypatch.setattr(runner,'save_checkpoint',original)
    resumed_manifest=runner.train(tmp_path,'ciao',config,resume=interrupted[0])
    actual=torch.load(resumed_manifest.parent/'last.pt',weights_only=False)
    for key in expected['model']:
        torch.testing.assert_close(actual['model'][key],expected['model'][key],atol=0,rtol=0)
    assert actual['numpy_rng']==expected['numpy_rng']
    assert actual['manifest']['optimizer_steps']==expected['manifest']['optimizer_steps']


def test_prepared_and_candidate_hash_tampering_is_rejected(tmp_path):
    _,info=setup_project(tmp_path,'ciao')
    p=tmp_path/'outputs/candidates/ciao/validation.npz'
    p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        load_candidates(tmp_path,'ciao','validation',info['preparation_id'])
    p=tmp_path/'outputs/splits/ciao/indices.npz'
    p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):
        load_prepared(tmp_path,'ciao')
