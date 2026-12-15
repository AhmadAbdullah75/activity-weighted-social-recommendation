"""Train one strictly deterministic validation control using the shared PDDSR runner."""
import argparse
import os
from pathlib import Path
import platform

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

from pddsr_track_b.controls import CONTROL_NAMES
from track_b_train_pddsr import run


def train(root, backup, control, seed, device, package_hash, target=100, diagnostic=False,
          cap=100, cadence=5, patience=4, robustness_scenario=None):
    if control not in CONTROL_NAMES:
        raise ValueError("Unknown retrained control")
    if robustness_scenario is not None and control not in ("strict_base", "strict_full"):
        raise ValueError("Robustness pilot uses only the paired base/full references")
    if device == "cuda":
        expected = ("3.12.13", "2.11.0+cu128", "2.0.2", "Tesla T4")
        if not torch.cuda.is_available():
            raise RuntimeError("Select a T4 GPU")
        actual = (platform.python_version(), str(torch.__version__), np.__version__,
                  torch.cuda.get_device_name(0))
        if actual != expected:
            raise RuntimeError(f"Original GPU environment required: {expected}; found {actual}")
    variant = "base" if control == "strict_base" else "full"
    graph_control = control if control in ("no_social_aggregation", "random_full_budget") else None
    return run(root, backup, seed=seed, variant=variant, device=device, package_hash=package_hash,
               target=target, diagnostic=diagnostic, graph_control=graph_control, deterministic=True,
               cap=cap, cadence=cadence, patience=patience, robustness_scenario=robustness_scenario)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", choices=CONTROL_NAMES, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 2026, 3027), default=42)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--package-sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--target", type=int, default=100)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--robustness-scenario", choices=("ratings_drop25", "ratings_drop50", "edges_add10", "edges_add30"))
    args = parser.parse_args()
    train(Path.cwd(), args.backup, args.control, args.seed, args.device,
          args.package_sha256, args.target, args.diagnostic, robustness_scenario=args.robustness_scenario)
