import copy
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
from pddsr_reproduction.models.components import behavioral_consistency,denoise,smooth_confidence,should_refresh,AttentionPool
from pddsr_reproduction.models.confidence import masked_pool,HistoryConfidence
from pddsr_reproduction.models.pddsr import PDDSR,TrainingGraph
from pddsr_reproduction.experiments.smoke import tiny_data,smoke


@pytest.fixture
def config():
    torch.set_num_threads(2)
    return yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/ciao.yaml').read_text())


def test_consistency_hand_example():
    assert behavioral_consistency({1:1,2:4,3:2},{1:2,2:1,4:4},1) == 2
    assert behavioral_consistency({}, {1:2},1) == 1


def test_eq15_threshold_and_rounding():
    edges = np.array([[u,v] for u,d in enumerate([0,4,5,10,100]) for v in range(d)])
    confidence = np.arange(len(edges),dtype=float)
    mask,ratio = denoise(edges,confidence,5)
    np.testing.assert_allclose(ratio,[0,0,.02*np.sqrt(np.log10(5)),.02,.02*np.sqrt(2)])
    # floor keeps all degree5/10 edges, drops2 of100, lowest confidence.
    assert mask.sum() == len(edges)-2
    assert not mask[19] and not mask[20] and mask[21]
    ceil,_ = denoise(edges,confidence,5,rounding='ceil')
    assert ceil.sum() == len(edges)-5


def test_restoration_and_confidence_ties():
    edges = np.array([[0,3],[0,1],[0,2],[0,4]])
    first,_ = denoise(edges,[4,3,2,1],5,epsilon=1,H=.6,gamma=0)
    assert first.tolist() == [True,True,False,False]
    second,_ = denoise(edges,[1,2,3,4],5,epsilon=1,H=.6,gamma=0)
    assert second.tolist() == [False,False,True,True] # removed edges CAN return
    tie,_ = denoise(edges,[1,1,1,1],5,epsilon=1,H=.6,gamma=0)
    assert tie.tolist() == [False,True,True,False]
    cumulative,_ = denoise(edges,[1,2,3,4],5,epsilon=1,H=.6,gamma=0,candidate_mask=first)
    assert not cumulative[~first].any()


def test_smoothing_shapes_no_history_gradient_and_schedule():
    old = torch.tensor([2.,-2.],requires_grad=True)
    current = torch.tensor([4.,6.],requires_grad=True)
    result = smooth_confidence(old,current,.5)
    assert result.tolist() == [3.,2.] and not result.requires_grad
    with pytest.raises(ValueError):
        smooth_confidence(old,current[:1],.5)
    assert [i for i in range(11) if should_refresh(i)] == [5,10]


def test_masked_pool_hand_values():
    tokens = torch.tensor([[[2.,4.],[4.,8.],[100.,200.]]])
    valid = torch.tensor([[True,True,False]])
    torch.testing.assert_close(masked_pool(tokens,valid),torch.tensor([[3.,6.]]))
    torch.testing.assert_close(masked_pool(tokens,valid,'max'),torch.tensor([[4.,8.]]))
    assert masked_pool(tokens,torch.zeros_like(valid)).eq(0).all()


def test_transformer_masking_padding_and_empty(config):
    torch.manual_seed(1)
    module = HistoryConfidence(8,config['transformer']).eval()
    values = torch.randn(1,4,8)
    mask = torch.tensor([[True,True,False,False]])
    with torch.no_grad():
        a = module.encode_tokens(values,mask)
        values[:,2:] = 100000
        b = module.encode_tokens(values,mask)
        alone = module.encode_tokens(values[:,:2],mask[:,:2])
        empty = module.encode_tokens(values,torch.zeros_like(mask))
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(a,alone,atol=1e-6,rtol=1e-5)
    assert empty.eq(0).all() and torch.isfinite(empty).all()


def test_complete_histories_across_length_buckets(config):
    data,splits = tiny_data('epinions')
    graph = TrainingGraph(data,splits)
    assert sum(map(len,graph.histories)) == len(splits['train'])
    assert all(np.array_equal(h,np.sort(h)) for h in graph.histories)
    model = PDDSR(data,config).eval()
    with torch.no_grad():
        a = model.confidence.encode_histories(np.arange(12),graph,model.item_embedding)
        model.confidence.config = dict(model.confidence.config,history_batch=1,attention_cells=1)
        b = model.confidence.encode_histories(np.arange(12),graph,model.item_embedding)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)


def test_attention_empty_histories_and_independent_mean():
    pool = AttentionPool(2)
    with torch.no_grad():
        for p in pool.parameters(): p.zero_()
        pool.project.weight.copy_(torch.eye(2))
    value = pool(torch.tensor([[1.,2.],[3.,4.]]),torch.zeros(2,2),torch.tensor([0,0]))
    torch.testing.assert_close(value[0],torch.tanh(torch.tensor([2.,3.])))
    assert value[1].eq(0).all()


@pytest.mark.parametrize('dataset',['ciao','epinions'])
def test_cpu_end_to_end_with_update_refresh_reload_and_chunking(tmp_path,config,dataset):
    config['dataset'] = dataset
    report = smoke(tmp_path,dataset,config)
    assert report['status'] == 'passed' and report['epochs'] == 5


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable on this host')
def test_cuda_end_to_end(tmp_path,config):
    assert smoke(tmp_path,'ciao',config,'cuda')['status'] == 'passed'
