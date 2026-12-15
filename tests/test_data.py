from pathlib import Path
import json
import numpy as np
import pytest
from scipy.io import savemat
from pddsr_reproduction.data.audit import load_array, file_audit, audit_dataset
from pddsr_reproduction.data.prepare import split_rows, training_statistics, RowIndex, prepare
from pddsr_reproduction.utils import digest


def test_split_counts_determinism_and_partition():
    a,b = split_rows(103,42),split_rows(103,42)
    assert [len(a[k]) for k in a] == [82,10,11]
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    assert len(np.unique(np.concatenate(list(a.values())))) == 103


def test_training_only_statistics_and_absolute_ceiling():
    r = np.array([[0,0,1],[0,1,5],[1,0,3],[1,1,0]])
    stats = training_statistics(r,np.array([0,1,2]),3,3)
    um,im,uc,ic,ub,ib = stats
    np.testing.assert_allclose(um,[3,3,3])
    np.testing.assert_allclose(im,[2,5,3])
    np.testing.assert_array_equal(ub,[1,0,1])
    np.testing.assert_array_equal(ib,[2,2,0])
    r[3,2] = 100
    for a,b in zip(stats,training_statistics(r,np.array([0,1,2]),3,3)):
        np.testing.assert_array_equal(a,b)


def test_ragged_index_complete_and_empty():
    x = RowIndex(np.array([2,0,2,0]),4)
    rows,groups = x.get([2,1,0])
    assert rows.tolist() == [0,2,1,3]
    assert groups.tolist() == [0,0,2,2]


def test_mat_variable_detection_and_hash(tmp_path):
    p = tmp_path/'rating.mat'
    savemat(p,{'wrong':np.zeros((2,5))})
    with pytest.raises(ValueError,match='expected variable'):
        load_array(p,'rating')
    savemat(p,{'rating':np.array([[1,2,3,4,5]],dtype=np.int32)})
    x,report = file_audit(p,tmp_path,'rating')
    assert report['sha256'] == digest(p) and report['bytes'] == p.stat().st_size
    assert report['shape'] == (1,5) and report['dtype'] == 'int32'


def test_hdf5_explicit_detection(tmp_path):
    p = tmp_path/'v73.mat'
    p.write_bytes(b'MATLAB 7.3'+b' '*150)
    with pytest.raises(ValueError,match='v7.3'):
        load_array(p,'rating')


@pytest.mark.parametrize('dataset,columns',[('ciao',5),('epinions',4)])
def test_prepare_preserves_rows_and_directed_self_links(tmp_path,dataset,columns):
    folder = tmp_path/'Dataset'/dataset
    folder.mkdir(parents=True)
    r = np.tile(np.array([[1,1,2,0,1],[1,1,2,4,1],[2,2,1,5,1]])[:,:columns],(10,1))
    t = np.array([[1,2],[1,2],[2,2]])
    savemat(folder/'rating.mat',{'rating':r})
    savemat(folder/'trustnetwork.mat',{'trustnetwork':t})
    hashes = [digest(p) for p in sorted(folder.iterdir())]
    info = prepare(tmp_path,dataset)
    assert info['counts']['rating_rows'] == 30
    assert info['counts']['unique_trust_edges'] == 2
    assert info['counts']['self_edges'] == 1
    assert sum(info['zero_rating_allocation'].values()) == 10
    assert info['overlap_unique_pairs']['train_test'] > 0
    assert hashes == [digest(p) for p in sorted(folder.iterdir())]


def test_supplied_files_and_cross_dataset_identity():
    root = Path(__file__).resolve().parents[1]
    if not all((root/'Dataset'/d/name).is_file()
               for d in ('ciao','epinions')
               for name in ('rating.mat','trustnetwork.mat')):
        pytest.skip('Requires original Ciao and Epinions files; see docs/DATASET.md')
    reports = [json.loads((root/'outputs/data_audit'/f'{d}.json').read_text()) for d in ['ciao','epinions']]
    for report in reports:
        for file in report['files'].values():
            p = root/file['relative_path']
            assert p.stat().st_size == file['bytes'] and digest(p) == file['sha256']
    assert reports[0]['files']['rating']['sha256'] != reports[1]['files']['rating']['sha256']
