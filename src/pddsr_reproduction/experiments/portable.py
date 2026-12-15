"""Portable input checks. No original host paths, network or cloud accounts."""
import hashlib
import json
from pathlib import Path


def verify_package(root):
    root=Path(root).resolve()
    manifest=json.loads((root/'portable_manifest.json').read_text())
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()
            and '__pycache__' not in p.parts and not any(x.endswith('.egg-info') for x in p.parts)
            and '.pytest_cache' not in p.parts and 'outputs' not in p.relative_to(root).parts}
    # Extra runtime files are allowed, but every packaged member must match.
    for name,meta in manifest['files'].items():
        p=root/name
        if not p.is_file() or p.stat().st_size!=meta['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError('Portable package member missing/changed: '+name)
    for name,meta in json.loads((root/'reference/portable_inputs.json').read_text())['raw_files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=meta['sha256']:
            raise ValueError('Supplied input hash mismatch: '+name)
    return dict(status='passed',files_verified=len(manifest['files']),contents=manifest['contents'])


def verify_regenerated(root):
    from ..data.prepare import load_prepared
    from ..evaluation.runner import load_candidates
    from ..utils.io import array_digest,write_json
    root=Path(root)
    reference=json.loads((root/'reference/portable_inputs.json').read_text())
    results={}
    for ds,expected in reference['datasets'].items():
        data,splits,info=load_prepared(root,ds)
        if info['preparation_id']!=expected['preparation_id']:
            raise ValueError('Preparation differs from approved package reference')
        for key,value in data.items():
            if array_digest(value)!=expected['data'][key]:raise ValueError('Regenerated array mismatch: '+ds+'/'+key)
        for key,value in splits.items():
            if array_digest(value)!=expected['splits'][key]:raise ValueError('Regenerated split mismatch: '+ds+'/'+key)
        for partition,x in expected['candidates'].items():
            rows,candidates,cm=load_candidates(root,ds,partition,info['preparation_id'])
            if array_digest(rows)!=x['rows'] or array_digest(candidates)!=x['candidates'] or cm['candidate_id']!=x['candidate_id']:
                raise ValueError('Regenerated candidate mismatch: '+ds+'/'+partition)
        results[ds]=dict(status='passed',preparation_id=info['preparation_id'],all_arrays_splits_candidates_equal=True)
    write_json(root/'outputs/logs/portable_regeneration.json',results)
    return results
