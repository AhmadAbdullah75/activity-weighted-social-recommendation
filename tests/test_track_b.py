import json

import numpy as np
import pytest

from pddsr_track_b.data import clean_pairs, groups, read_arrays, seed_data, write_arrays
from pddsr_track_b.ranking import full_ranking, sampled_candidates, top_items, user_candidates, user_metrics
from pddsr_track_b.profile import model_inputs, rating_errors, validation_users


def test_pair_cleaning_and_split():
    # User 10 has one pair, 20 has two, 30 has three, and 40 is graph-only.
    ratings = np.array([[10, 1, 8, 5, 0], [10, 1, 8, 4, 0], [10, 2, 8, 0, 0],
                        [20, 1, 8, 4, 0], [20, 2, 8, 5, 0],
                        [30, 1, 8, 4, 0], [30, 2, 8, 3, 0], [30, 3, 8, 5, 0]])
    data, counts = clean_pairs(ratings, np.array([[40, 30], [30, 10]]))
    assert (counts["clean_pairs"], counts["zeros_removed"], counts["graph_only_users"]) == (6, 1, 1)
    assert data["ratings"][0] == 4.5
    assert data["edges"].tolist() == [[3, 2], [2, 0]]
    split, _ = seed_data(data, 42)
    again, _ = seed_data(data, 42)
    for name in split:
        np.testing.assert_array_equal(split[name], again[name])
    assert split["user_activity"].tolist() == [1, 1, 1, 0]
    assert data["pairs"][split["validation"], 0].tolist() == [2]
    assert data["pairs"][split["test"], 0].tolist() == [1, 2]
    assert sorted(np.r_[split["train"], split["validation"], split["test"]]) == list(range(6))


def test_groups_keep_ties_and_drop_empty_bands():
    labels, cutoffs, bands = groups(np.array([1, 1, 1, 1, 1, 6]), np.ones(6, dtype=bool))
    assert cutoffs == [1, 1] and bands == [0, 2]
    assert labels.tolist() == [0, 0, 0, 0, 0, 1]


def test_archive_checks(tmp_path):
    arrays = {"pairs": np.array([[0, 1], [0, 2]], dtype="<i4")}
    m = write_arrays(tmp_path, arrays, {"policy": "fixture"})
    actual, loaded = read_arrays(tmp_path)
    assert loaded == m
    np.testing.assert_array_equal(actual["pairs"], arrays["pairs"])
    m["policy"] = "tampered"
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="identity mismatch"):
        read_arrays(tmp_path)


def test_full_ranking_masks_and_ties():
    data = {"pairs": np.array([[0, 1], [0, 2], [0, 5], [0, 7], [0, 9], [1, 8]])}
    arrays = dict(catalogue=np.arange(10), test_targets=np.array([2, 4]), test_users=np.array([0]),
                  activity_group=np.array([0, 1]), degree_group=np.array([2, 1]))
    candidates, targets = user_candidates(data, arrays, "test", 0)
    assert candidates.tolist() == [0, 3, 4, 5, 6, 8, 9]
    assert targets.tolist() == [5, 9]
    scores = np.array([0., 99., 99., 1., 2., 3., 2., 99., 0., 2.])
    def score(user, items):
        assert user == 0
        return scores[items]
    expected = [5, 4, 6, 9, 3, 0, 8]
    for chunk in [1, 2, 10]:
        assert top_items(0, candidates, score, k=7, chunk=chunk).tolist() == expected
        assert top_items(0, candidates, score, k=3, chunk=chunk).tolist() == expected[:3]
    report = full_ranking(data, arrays, "test", score, chunk=2)
    assert report["evaluated_users"] == 1
    assert report["metrics"]["map@20"] == pytest.approx(0.75)
    assert report["metrics"]["ndcg@20"] == pytest.approx((1 + 1 / np.log2(5)) / (1 + 1 / np.log2(3)))
    with pytest.raises(ValueError, match="every eligible"):
        full_ranking(data, arrays, "test", score, users=[0])
    hand = user_metrics(np.array(expected), targets, (3,))
    assert hand["recall@3"] == 0.5
    assert hand["precision@3"] == pytest.approx(1/3)


def test_fractional_training_features_and_macro_rating_error():
    data, _ = clean_pairs(
        np.array([[1, 1, 0, 4, 0], [1, 1, 0, 5, 0], [2, 1, 0, 3, 0]]), np.array([[1, 2]])
    )
    arrays, _ = seed_data(data, 42)
    md, graph = model_inputs(data, arrays, "item_id")
    np.testing.assert_allclose(md["user_mean"], [4.5, 3])
    np.testing.assert_allclose(md["item_mean"], [3.75])
    assert md["user_bias"].tolist() == [1, 1]
    assert graph.train[:, :2].dtype.kind == "i"
    values = rating_errors([3, 3, 3], [3, 5, 7], [0, 0, 1])
    assert values["mae"] == 2
    assert values["user_macro_mae"] == 2.5
    assert values["user_macro_rmse"] == pytest.approx((np.sqrt(2) + 4) / 2)


def test_sampled_candidate_cap_and_stratified_validation():
    data = {"pairs": np.array([[0, 1], [0, 2], [0, 8]])}
    arrays = dict(catalogue=np.arange(250), validation_targets=np.array([2]),
                  validation_users=np.array([0]), activity_group=np.array([1]))
    for budget, count in [(99, 100), (1000, 248)]:
        out = sampled_candidates(data, arrays, "validation", 42, budget)
        assert out["offsets"].tolist() == [0, count]
        assert len(np.unique(out["items"])) == count
        assert 8 in out["items"] and 1 not in out["items"] and 2 not in out["items"]
        np.testing.assert_array_equal(out["items"], sampled_candidates(data, arrays, "validation", 42, budget)["items"])
    users = validation_users(dict(validation_users=np.arange(6), activity_group=np.repeat(np.arange(3), 2)), 42, 3)
    assert sorted(users // 2) == [0, 1, 2]
