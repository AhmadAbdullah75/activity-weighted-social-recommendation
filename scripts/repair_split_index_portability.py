"""Guarded in-session repair for the original77749d6... portable archive.

Run from the extracted project. Nothing is patched unless ALL six original
split references match after a lossless int32 cast. No rows are changed.
Then rerun notebook Cell4 to regenerate serialized artifacts consistently.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from pddsr_reproduction.utils.io import array_digest,write_json

root=Path.cwd()
reference=json.loads((root/'reference/portable_inputs.json').read_text())
checked={}
for ds in ['ciao','epinions']:
    with np.load(root/'outputs/splits'/ds/'indices.npz',allow_pickle=False) as splits:
        for key in ['train','validation','test']:
            original=splits[key]
            normalized=original.astype(np.int32)
            if not np.array_equal(original,normalized):
                raise ValueError('Integer cast is not lossless; no repair applied')
            if array_digest(normalized)!=reference['datasets'][ds]['splits'][key]:
                raise ValueError(f'Actual split indices differ: {ds}/{key}; no repair applied')
            checked[f'{ds}/{key}']=dict(dtype=str(original.dtype),rows=len(original),reference_values_match=True)
source=root/'src/pddsr_reproduction/data/prepare.py'
text=source.read_text(encoding='utf-8')
old='order = np.random.default_rng(seed).permutation(n)'
new=old+'.astype(np.int32)'
before=hashlib.sha256(source.read_bytes()).hexdigest()
if new not in text:
    if text.count(old)!=1:raise ValueError('Unexpected source; no repair applied')
    text=text.replace(old,new,1)
    source.write_text(text,encoding='utf-8')
write_json(root/'outputs/logs/split_index_portability_repair.json',
    dict(cause='platform-default integer width in split artifact',checked=checked,
         source_before_sha256=before,source_after_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
         scientific_change=False,action='rerun Cell4 before CUDA preflight; no final runs have been executed'))
print('All six split index sequences match the original reference. Explicit int32 serialization is now set. Rerun Cell4.')
