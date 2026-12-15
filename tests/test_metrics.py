import numpy as np
import pytest
from pddsr_reproduction.evaluation.metrics import rating_metrics,ranking_metrics,positive_ranks
from pddsr_reproduction.evaluation.candidates import sample_negative,make_candidates
from pddsr_reproduction.experiments.smoke import tiny_data


def test_hand_calculated_rating_errors():
    x = rating_metrics([1,3,5],[2,3,3])
    assert x['MAE'] == 1
    assert x['RMSE'] == pytest.approx(np.sqrt(5/3))


def test_two_ndcg_definitions_and_ap_independent_example():
    # One target at rank1, another rank2, another missed at rank21.
    x = ranking_metrics([1,2,21])
    standard = (1+1/np.log2(3))/3
    assert x['Recall@10'] == pytest.approx(2/3)
    assert x['Precision@10'] == pytest.approx(1/15)
    assert x['MAP@10'] == .5
    assert x['NDCG_standard@10'] == pytest.approx(standard)
    assert x['NDCG_literal@10'] == pytest.approx(standard/4.543559338088345)
    assert ranking_metrics([1])['NDCG_literal@20'] == pytest.approx(1/7.040268381923512)
    assert ranking_metrics([1])['NDCG_literal@10'] < .221


def test_ties_do_not_favor_positive_column():
    assert positive_ranks([[.5,.5,.7,.1]],[[8,2,9,1]]).tolist() == [3]


def test_negative_uniqueness_and_exclusion():
    rng = np.random.default_rng(1)
    n = sample_negative(rng,np.arange(130),set(range(20)),99)
    assert len(n) == len(np.unique(n)) == 99 and n.min() >= 20
    with pytest.raises(ValueError):
        sample_negative(rng,np.arange(100),{1,2},99)


def test_case_candidates_train_catalogue_and_all_known_exclusions(tmp_path):
    data,splits = tiny_data('ciao')
    info = dict(preparation_id='synthetic')
    make_candidates(tmp_path,'ciao',data,splits,info,'validation',42)
    with np.load(tmp_path/'outputs/candidates/ciao/validation.npz') as x:
        assert len(x['rows']) == len(splits['validation']) > 0
        for row,items in zip(x['rows'],x['candidates']):
            u,i,_ = data['ratings'][row]
            assert items[0] == i and len(np.unique(items)) == 100
            known = set(data['ratings'][data['ratings'][:,0]==u,1])
            assert not (known & set(items[1:]))
            assert (data['item_count'][items[1:]] > 0).all()
