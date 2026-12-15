"""Regression checks for graph policies and exact strict-training checkpoint recovery."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from track_b_retrained_controls import train
from pddsr_track_b.controls import controlled_mask
from pddsr_track_b.data import clean_pairs, seed_data, write_arrays


def test_random_policy_preserves_each_user_count_and_original_candidates():
    edges = np.array([[u, v] for v in range(3, 23) for u in range(3)])
    confidence_mask = (np.arange(len(edges)) // 3) % 2 == 0
    a = controlled_mask(edges, confidence_mask, 25, "random_full_budget", 42, 5)
    b = controlled_mask(edges, confidence_mask, 25, "random_full_budget", 42, 5)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.bincount(edges[a, 0], minlength=25),
                                  np.bincount(edges[confidence_mask, 0], minlength=25))
    assert not controlled_mask(edges, confidence_mask, 25, "no_social_aggregation", 42, 0).any()
    assert not np.array_equal(a, confidence_mask)
    assert not np.array_equal(a, controlled_mask(edges, confidence_mask, 25, "random_full_budget", 42, 10))


def toy_project(root, social_offsets=(1, 2, 3)):
    data, _ = clean_pairs(
        np.array([[u, i, 0, 4 + i % 2, 0] for u in range(1, 9) for i in range(1, 9)]),
        np.array([[u, (u - 1 + offset) % 8 + 1] for u in range(1, 9) for offset in social_offsets]),
    )
    arrays, _ = seed_data(data, 42)
    common = write_arrays(root / "outputs/track_b/ciao/common", data, {"policy": "test"})
    write_arrays(root / "outputs/track_b/ciao/seed_42", arrays,
                 {"policy": "test", "seed": 42, "common_id": common["artifact_id"]})
    config = yaml.safe_load((Path(__file__).parents[1] / "configs/ciao.yaml").read_text())
    # A small fixture exercises a real graph refresh at epoch two.
    config["refresh_interval"] = 2
    config["epsilon"] = 1
    config["H"] = .95
    config["cpu_threads"] = 1
    config["transformer"]["checkpoint_attention"] = False
    (root / "configs").mkdir()
    (root / "configs/ciao.yaml").write_text(yaml.safe_dump(config))
    source = root / "src/pddsr_track_b"
    source.mkdir(parents=True)
    (source / "fixture.py").write_text("# source identity fixture")


def load_state(path):
    from io import BytesIO
    with ZipFile(path) as archive:
        return torch.load(BytesIO(archive.read("last.pt")), weights_only=False, map_location="cpu")


@pytest.mark.parametrize("control", ["strict_base", "strict_full", "no_social_aggregation", "random_full_budget"])
def test_strict_control_resume_matches_uninterrupted_training(tmp_path, control):
    prior_determinism = torch.are_deterministic_algorithms_enabled()
    toy_project(tmp_path)
    try:
        direct = tmp_path / "direct.zip"
        resumed = tmp_path / "resumed.zip"
        args = dict(root=tmp_path, control=control, seed=42, device="cpu", package_hash="fixture",
                    diagnostic=True, cap=4, cadence=2, patience=4)
        completed = train(backup=direct, target=4, **args)
        first = train(backup=resumed, target=1, **args)
        assert first["completed_epochs"] == 1 and first["status"] == "paused"
        recovered = train(backup=resumed, target=4, **args)
        a, b = load_state(direct), load_state(resumed)
        assert completed["selected_epoch"] == recovered["selected_epoch"]
        assert completed["selected_ndcg20"] == recovered["selected_ndcg20"]
        for name in a["model"]:
            assert torch.equal(a["model"][name], b["model"][name]), name
        np.testing.assert_array_equal(a["retained"], b["retained"])
        assert a["numpy_rng"] == b["numpy_rng"]
        assert torch.equal(a["torch_rng"], b["torch_rng"])
        assert a["binding"]["execution_context"]["deterministic_algorithms"]
        assert recovered["status"] == "completed"
        if control == "no_social_aggregation":
            assert not a["retained"].any()
            assert all(row["refresh"]["retained_edges"] == 0 for row in a["logs"] if "refresh" in row)
        else:
            assert 0 < a["retained"].sum() < len(a["retained"])
    finally:
        torch.use_deterministic_algorithms(prior_determinism)
