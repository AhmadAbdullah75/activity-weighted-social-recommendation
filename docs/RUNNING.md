# Execution instructions

## Local CPU checks

Use Python 3.12. Create a virtual environment outside OneDrive if necessary:

```bash
python -m venv .venv
# Activate .venv using your operating system's activation command.
python -m pip install -e ".[verification]"
python -m pytest -q
```

These small-graph tests check implementations, ranking formulas, recovery, source/data binding and held-out isolation. They do not rerun the full measured GPU benchmark. The dependency ranges in pyproject.toml support local checks. Existing requirements-cpu.txt / requirements-portable.txt preserve historical environments and should not replace a cloud CUDA torch installation.

## Exact final Colab / Kaggle notebooks

Use a Tesla T4 GPU and open these notebooks in `outputs/track_b/cloud/`:

1. `diffnet_memory_confirmation_seed271828_v3_run_all.ipynb`: LightGCN, DiffNet++ and final memory scoring. Upload/attach `pddsr_diffnet_memory_confirmation_v3.zip` when requested.
2. `fresh_baselines_seed271828_run_all.ipynb`: SVD++, NeuMF, TrustMF and GraphRec. Upload/attach `pddsr_fresh_remaining_comparisons_v1.zip`.
3. `fresh_basepaper_seed271828_run_all.ipynb`: documented PDDSR reconstruction. Use the same remaining-comparisons input ZIP.

The notebooks verify package hashes and configure the recorded Python 3.12.13 / PyTorch 2.11.0+cu128 / NumPy 2.0.2 environment. Colab requires Drive authorization and package upload. Kaggle requires the ZIP as a private attached input and internet access for dependency setup. Read each notebook's instructions before Run all.

Epoch backups support resumption in the matching environment. Preserve the frozen ZIPs unchanged: notebooks reject altered packages. They contain historical source snapshots; a new package would be a new experiment, not a byte-identical continuation.

## Inspect existing measured evidence

`project_archive/track_b/revision_v3/*/measured_outputs/` contains extracted original summaries and per-user ranked-item exports. Check aggregate scores in `outputs/revision_v3/fresh_benchmark/comparison.json`.

Original results ZIP hashes are retained alongside their verification reports. Full checkpoint ZIPs are excluded to keep the Git repository small. The archive verifier scripts require those exact original ZIPs; extracted JSON alone cannot satisfy their checkpoint checks. The statistical-analysis script also expects those archives. No fresh training is necessary to inspect the committed measurements.
