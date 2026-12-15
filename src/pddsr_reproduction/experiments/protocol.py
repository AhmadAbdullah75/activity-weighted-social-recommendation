"""Fixed reconstruction decision, recorded before final testing."""
from pathlib import Path
from ..utils import identity,write_json

DECISION = dict(calibration='none; use fixed reconstruction configuration',selection='NDCG_standard@10',
    improvement='strictly greater than previous best; exact ties retain earlier epoch',
    stopping='stop after 10 consecutive completed validation epochs without improvement, or 100 completed training epochs',
    validation='all eligible validation cases after every completed epoch and any scheduled refresh',
    provenance='selection K=10 and epoch cap100 are reconstruction choices; patience10 is stated for paper runtime study, adopted here',
    qualifications=['unmatched raw-row preprocessing','unresolved author architecture details','Epinions release provenance unverified',
        'standard NDCG is not the verified author implementation; also report literal printed NDCG'],
    test='all approved cases including training-overlap positives; no test tuning')


def record_protocol(root,configs,preparations):
    for d,c in configs.items():
        if c['dataset']!=d or c['epochs']!=100 or c['patience']!=10:
            raise ValueError('Fixed GPU protocol requires dataset match, cap100 and patience10')
    value=dict(decision=DECISION,configurations=configs,preparation_ids=preparations)
    value['protocol_id']=identity(value)
    write_json(Path(root)/'outputs/gpu_protocol.json',value)
    return value
