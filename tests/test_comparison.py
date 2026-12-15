import csv
import json
from pathlib import Path
import pytest
from pddsr_reproduction.experiments.compare import compare


def test_pending_comparison_does_not_substitute_targets(tmp_path):
    source=Path(__file__).resolve().parents[1]/'reference/published_results.csv'
    (tmp_path/'reference').mkdir()
    (tmp_path/'reference/published_results.csv').write_bytes(source.read_bytes())
    folder=compare(tmp_path)
    rows=list(csv.DictReader((folder/'combined_published_vs_reproduced.csv').open()))
    assert len(rows)==24
    assert all(r['reproduced_value']=='pending' and r['run_count']=='0' for r in rows)
    assert sum(r['published_value']=='not reported' for r in rows)==4
    assert sum(r['definition']=='literal' for r in rows)==4


def test_pilot_comparison_is_rejected(tmp_path):
    p=tmp_path/'pilot.json'
    p.write_text(json.dumps(dict(run_kind='pilot',partition='test')))
    with pytest.raises(ValueError,match='full-run'):
        compare(tmp_path,[p])
