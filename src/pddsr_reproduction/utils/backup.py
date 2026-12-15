"""Bounded best/last retention and explicit export, no account/browser assumptions."""
import os
import shutil
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from .io import digest,write_json

RUN_FILES=('best.pt','last.pt','manifest.json','learning_log.json','frozen_protocol.json')


def sync_run(folder,durable_root,dataset):
    if durable_root is None:
        return None
    target=Path(durable_root)/dataset/'full'/Path(folder).name
    target.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name in RUN_FILES:
        source=Path(folder)/name
        if not source.exists(): continue
        destination=target/name
        sha=digest(source)
        if not destination.exists() or digest(destination)!=sha:
            temporary=destination.with_name(destination.name+'.copying')
            shutil.copy2(source,temporary)
            if digest(temporary)!=sha:
                raise IOError('Durable copy hash mismatch')
            os.replace(temporary,destination)
        hashes[name]=sha
    write_json(target/'backup_integrity.json',hashes)
    return str(target)


def export_results(root,destination):
    root,destination=Path(root),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    files=[]
    for ds in ['ciao','epinions']:
        for folder in (root/'outputs/checkpoints'/ds/'full').glob('*'):
            files.extend(folder/name for name in RUN_FILES if (folder/name).exists())
    for branch in ['logs','metrics','comparisons','data_audit','preflight']:
        folder=root/'outputs'/branch
        files.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ['.json','.md','.csv','.txt'])
    for branch in ['processed','splits','candidates']:
        files.extend((root/'outputs'/branch).rglob('*.json'))
    if (root/'outputs/gpu_protocol.json').exists(): files.append(root/'outputs/gpu_protocol.json')
    if (root/'outputs/execution.json').exists(): files.append(root/'outputs/execution.json')
    with ZipFile(destination,'w',ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            z.write(p,p.relative_to(root).as_posix())
    return dict(path=str(destination),sha256=digest(destination),bytes=destination.stat().st_size,
                files=len(set(files)),contains_raw_datasets=False,contains_prepared_arrays=False,
                contains_splits_arrays=False,contains_candidates_arrays=False,
                durability='local export only; download/save version or copy to user-selected persistent storage')
