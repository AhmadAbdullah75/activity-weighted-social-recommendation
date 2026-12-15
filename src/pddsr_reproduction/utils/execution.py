"""Execution packing only: never changes examples, objective or history lengths."""
import json
from pathlib import Path
import torch

DEFAULTS = dict(history_batch=64, attention_cells=1000000, confidence_batch=1024,
                representation_batch=256, score_chunk=4096, candidate_batch=128)


def execution_settings(overrides=None):
    settings = dict(DEFAULTS)
    if overrides:
        if set(overrides)-set(settings):
            raise ValueError('Unknown execution setting; scientific changes are not allowed here')
        settings.update(overrides)
    if any(not isinstance(v,int) or isinstance(v,bool) or v<1 for v in settings.values()):
        raise ValueError('Execution packing values must be positive integers')
    return settings


def apply_execution(model, settings):
    model.confidence.config.update({k:settings[k] for k in ['history_batch','attention_cells']})


def configure_numerics():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
