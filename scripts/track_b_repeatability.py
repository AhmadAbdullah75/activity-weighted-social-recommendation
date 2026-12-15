"""Run one original training epoch to audit repeatability before pruning."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def run_probe(root, output, mode, replicate, device, diagnostic=False):
    if mode == "strict":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import platform
    import torch
    from track_b_train_pddsr import run
    from pddsr_reproduction.utils.io import digest, write_json
    if mode == "strict":
        torch.use_deterministic_algorithms(True)
    elif torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("Original-mode process unexpectedly has deterministic algorithms enabled")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / "repeatability_manifest.json").read_text())
    report_path = output / "probe.json"
    protocol = dict(kind="pre_refresh_repeatability", mode=mode, replicate=replicate, seed=42,
                    device=device, diagnostic=diagnostic, audit_id=manifest["audit_id"],
                    target_epoch=1, variant="base", validation_scored=False, test_scored=False)
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
            raise RuntimeError("Use Tesla T4 for comparison with the measured runs")
        expected = ("3.12.13", "2.11.0+cu128", "2.0.2")
        if (platform.python_version(), str(torch.__version__), np.__version__) != expected:
            raise RuntimeError("GPU audit requires the original Python/PyTorch/NumPy versions")
    metadata = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                    cuda_build=torch.version.cuda,
                    cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    backup = output / "epoch1.zip"
    try:
        report = run(root, backup, seed=42, variant="base", device=device,
                     package_hash=manifest["original_training_package_sha256"], target=1,
                     diagnostic=diagnostic)
    except RuntimeError as error:
        if mode != "strict" or "determin" not in str(error).lower():
            raise
        write_json(report_path,dict(protocol=protocol, environment=metadata,
                                    status="strict_mode_unsupported", error=str(error)))
        print("Strict-mode diagnostic:", str(error), flush=True)
        return
    if report["completed_epochs"] != 1 or report["selected_epoch"] is not None:
        raise ValueError("Expected exactly one epoch before any validation or pruning")
    log = report["epochs"][0]
    if "refresh" in log or "validation" in log:
        raise ValueError("Repeatability probe reached a refresh or validation")
    with ZipFile(backup) as bundle:
        raw = bundle.read("last.pt")
        if sha256(raw).hexdigest() != report["files"]["last.pt"]:
            raise ValueError("Probe checkpoint checksum differs")
        state = torch.load(BytesIO(raw), map_location="cpu", weights_only=False)
    if not np.asarray(state["retained"]).all():
        raise ValueError("Pre-refresh probe has removed original edges")
    write_json(report_path, dict(protocol=protocol, environment=metadata, status="completed",
                                checkpoint_sha256=digest(backup), state_sha256=sha256(raw).hexdigest(),
                                epoch_log=log, all_original_edges_retained=True))
    print(mode, replicate, "one epoch saved", flush=True)


def compare(first, second, atol=1e-6, rtol=1e-5):
    import torch
    reports = [json.loads((path / "probe.json").read_text()) for path in (first, second)]
    if any(report["status"] != "completed" for report in reports):
        return dict(status="unsupported", probes=reports)
    a, b = reports
    for key in ("audit_id", "mode", "seed", "device", "diagnostic", "target_epoch", "variant"):
        if a["protocol"][key] != b["protocol"][key]:
            raise ValueError("Different probe protocols")
    if a["environment"] != b["environment"]:
        raise ValueError("Different probe environments")
    states = []
    for folder, report in zip((first, second), reports):
        with ZipFile(folder / "epoch1.zip") as bundle:
            raw = bundle.read("last.pt")
        if sha256(raw).hexdigest() != report["state_sha256"]:
            raise ValueError("Saved probe state differs")
        states.append(torch.load(BytesIO(raw), map_location="cpu", weights_only=False))
    model_a, model_b = states[0]["model"], states[1]["model"]
    if model_a.keys() != model_b.keys():
        raise ValueError("Model parameter keys differ")
    max_abs, differing, within = 0., 0, True
    for key in model_a:
        left, right = model_a[key], model_b[key]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError("Parameter layout differs")
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError("Nonfinite probe parameters")
        delta = (left.double()-right.double()).abs()
        max_abs = max(max_abs, float(delta.max()) if delta.numel() else 0.)
        differing += int((left != right).sum())
        within = within and torch.allclose(left, right, atol=atol, rtol=rtol)
    return dict(status="compared", mode=a["protocol"]["mode"], atol=atol, rtol=rtol,
                parameter_elements_differing=differing, parameters_bitwise_equal=differing==0,
                parameters_within_tolerances=bool(within), max_absolute_parameter_difference=max_abs,
                epoch_losses=[r["epoch_log"]["loss_sum"] for r in reports],
                loss_absolute_difference=abs(a["epoch_log"]["loss_sum"]-b["epoch_log"]["loss_sum"]),
                environment=a["environment"],
                scope="One complete training epoch before pruning; no validation or test evaluation. Diagnostic CPU checks use one batch.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("original","strict"),required=True)
    parser.add_argument("--replicate",choices=("a","b"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--diagnostic",action="store_true")
    args=parser.parse_args()
    run_probe(Path.cwd(),args.output,args.mode,args.replicate,args.device,args.diagnostic)
