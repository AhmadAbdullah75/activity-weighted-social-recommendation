# Track B: shared Ciao data and full-ranking evaluator

Status: local setup verified. No Track B training or test scores have been produced. This is engineering documentation, not submission prose.

Track B is separate from the finished raw-row Ciao and Epinions experiments (Track A). The existing raw files, trained source and results archive were not changed. The downloaded Track A results ZIP still matches its recorded SHA256.

## Data and identities

Run from the project root in PowerShell:

```powershell
$env:PYTHONPATH = 'src'
python -m pddsr_track_b.data
python -m pytest -q
```

The preparation checks both original Ciao file hashes. It keeps ratings 1–5, removes 34 zero records, and averages repeated valid ratings per user–item pair (1,433 excess rows). The result has 282,619 unique pairs, 7,375 users, 105,096 items and 111,781 original directed trust links. Fractional rating averages are preserved. There is no global degree filter. The files are saved under `outputs/track_b/ciao` with content hashes; use `read_arrays` to verify them and match each split manifest to the common artifact ID.

The split starts with sorted clean pairs. For each user, shuffle their pair indices using the seed's NumPy generator. For at least three pairs, allocate max(1, floor(n/10)) to validation, min(floor(8n/10), n minus validation minus one) to training, and the remainder to test. For one pair, use training only; for two, use one training and one test pair. Every clean pair occurs exactly once. This produces 222,963 training, 26,371 validation and 33,285 test pairs per seed; the assignments vary across seeds.

| Seed | Eligible validation users | Eligible test users | Validation targets | Test targets |
|---|---:|---:|---:|---:|
| 42 | 5,670 | 6,289 | 15,383 | 19,686 |
| 2026 | 5,666 | 6,322 | 15,287 | 19,563 |
| 3027 | 5,721 | 6,302 | 15,374 | 19,647 |

Training item counts and distinct rating activity come from training pairs only; social degree comes from the original directed trust snapshot. Activity and degree tertiles use the nearest-rank cutoffs among training users, with equal counts kept in one band and empty bands collapsed. Here the activity cutoffs are 9 and 23, and the degree cutoffs are 2 and 7; no bands collapsed. Cold-item counts, exclusions and group grids are in `summary.json`.

## Scoring and verification

The full-ranking evaluator accepts a model's raw score function. Each eligible held-out user has at least one rating of 4 or higher on an item that appeared in training. Rank all training-catalogue items not already known to that user, adding back that partition's warm relevant targets. Other known-item identities are used only to mask candidates, never as model training inputs. Score in chunks and retain only the current top 20. Break ties by ascending item ID. Average Recall, Precision, MAP and standard binary NDCG at 10 and 20 equally across eligible users. A validation subset is explicitly marked; the final test function rejects subset requests.

The unit tests use hand-checkable duplicate pairs, sparse user histories, tied counts, tampered manifests and a multi-positive ranking example. All three saved splits were read back and independently regenerated with identical arrays. A CPU pipeline check scored approximately 5.77 million candidates for 64 validation users using synthetic constant scores; this was a wiring check, not a trained-model result or a GPU runtime estimate. The workspace suite passed 43 tests with one skip.

## GPU profiling package

The PDDSR model is now connected to the shared inputs; training-only means and bias categories preserve fractional averages. A separate runner preserves the original model and BCE+BPR objective. Shared sampled-candidate generation and micro/user-macro rating metrics have unit tests; the profiling notebook uses only full-catalogue validation, not sampled or final test scores.

- Notebook: `outputs/track_b/cloud/track_b_ciao_gpu_profile.ipynb`.
- Input: `outputs/track_b/cloud/pddsr_track_b_profile.zip` (prepared seed-42 arrays, configuration, and source; no raw files or old checkpoints).
- Run setup cells, then Pass 1 and Pass 2 separately on a GPU. Save `track_b_probe_backup.zip` after each pass. Each pass trains one complete epoch and evaluates a fixed, activity-stratified 64-user validation subset over their full eligible catalogues. Rating validation uses all validation pairs. Pass 2 loads model, optimizer, random states, and graph state from the saved epoch. A restored run must match the source, data, configuration, and recorded runtime. See the notebook for recovery after a disconnect.
- Current checks: 45 tests passed, one skipped. A two-step CPU diagnostic on real inputs successfully saved and resumed. Comparison to an uninterrupted CPU run reproduced losses and ranking scores, with small weight and rating-error differences; no bitwise weight equivalence is claimed. Package integrity and notebook syntax were checked.

## Measured cloud probe

The user supplied Colab output for both passes. Pass 2 reports `resumed_after: 1`, two completed epochs and `profile_finished`. Each epoch took 218 steps. Training took 91.69 s and 90.87 s; validation took 2.02 s and 2.03 s including full-catalogue ranking for the fixed 64-user subset (5,778,629 candidate scores) and rating evaluation on all 26,371 validation pairs. Peak allocated CUDA memory was approximately 121 MiB. No scheduled refresh took place before epoch 5. The probe ranking metrics were zero at both epochs; neither epoch is a final or selected result.

Pass 2 export SHA256: `37585ff3f27d3e22e224fd5bffb143722930387726a5b412d3052c91f3782618`. The downloaded Pass 2 ZIP and its checkpoint hash were verified; it records Tesla T4 and PyTorch 2.11.0+cu128. This verifies a same-session resume, not a cross-provider restore.

At the measured training pace, 10 epochs take approximately 15 minutes for training alone, or approximately 16 minutes including validation of this size each epoch, before session setup, refresh and export. All-user validation, the 300-user selection subset, other models and robustness checks were not timed by this probe. Do not extrapolate a total deadline from the probe alone.

## Activity-aware retention and the epoch-5 check

Track B now has the baseline, full activity-plus-floor, activity-only and floor-only retention variants. The proposed rule uses training-only distinct rating counts and the lower activity cutoff for tau; it preserves confidence sorting and original-edge candidates at every refresh. Lambda=1 and floor=0 call the original base pruning function. The current diagnostic setting is lambda=0.5 and floor=2, not a tuned model. The frozen pruning parameters in the short check yield 110,030 retained edges for base and floor-only and 110,162 for full and activity-only on all three Ciao splits. A floor of two never binds at these settings. That is a graph-policy result, not a ranking gain; do not attribute any later gain to the floor at these settings.

New notebook: `outputs/track_b/cloud/track_b_ciao_refresh_check.ipynb`. Upload the **new** `pddsr_track_b_refresh.zip`, containing the prepared seed-42 arrays and source. Start fresh, not from the earlier two-epoch diagnostic. Run matched base and full in two chunks each (epochs 1–3 and resumed epochs 4–5). At epoch 5, each refreshes the graph and ranks on the fixed, activity-stratified 300-user validation subset; rating validation uses all validation pairs. Save each backup ZIP before running the next chunk. No test evaluation, checkpoint selection claim or final improvement claim is supported by this check.

Verification: 46 tests passed, one skipped. In a fresh extraction of the new ZIP, both CPU diagnostics (one batch per epoch, three validation users) resumed from epoch 3, refreshed at epoch 5, retained the expected edge counts, and completed validation. The full GPU checks remain to be run; at the previous measured pace the 10 complete training epochs together take about 15 minutes before validation, setup and backups.

The six comparators still need implementations and measured runs. Do not use the frozen Track A results as the matched PDDSR comparison. Overall full-catalogue validation NDCG@20 guides the new ranking work; final test results must not guide model choices.

## Continue the matched check to epoch 10

The verified epoch-5 GPU reports use the same seed, model settings and 300 validation users; the only difference in the recorded bindings is the retention variant. Both recorded NDCG@20 of 0.00171630. The proposed variant retained 132 extra links. At the end of epoch 5 the graphs had just changed, so the next five epochs are the first training epochs that use those differing graphs.

- Open `outputs/track_b/cloud/track_b_ciao_continue_to_10.ipynb`. Choose the same Colab T4 runtime used for epoch 5. Setup requires Python 3.12.13, PyTorch 2.11.0+cu128 and NumPy 2.0.2, along with the original source, inputs and settings. Kaggle can be used only with a matching environment; do not bypass this check if versions differ.
- Upload the new `pddsr_track_b_continue.zip`. It contains both trusted epoch-5 checkpoints, their reports, the exact refresh-package source and the prepared seed-42 Ciao artifacts. There is no separate checkpoint upload for a fresh start. All input bytes are checked; the runner extends only the diagnostic cap to ten in a new copy of each checkpoint. Original state and reports stay in the project archive.
- In Colab use Runtime → Run all, and select the input ZIP at the upload prompt. The four chunks (base 6–8, base 9–10, proposed 6–8, proposed 9–10) run in order. The final cell requests one download, `track_b_continue_all_backups.zip`, containing both continuation backups. If the browser blocks it, use Files; on Kaggle, use Output. Confirm the download before disconnecting. In a live runtime after an error, the download cell can save any already exported chunks. A runtime deletion before downloading can still lose progress. Send the outputs from numbered cells 2 and 4; final backups should say epoch 10 and `profile_finished`. If a new runtime produces a compatibility error, save the error output rather than switching versions mid-run.
- At the previous measured rates, the additional ten training epochs together take about 15 minutes, plus setup, evaluation, export and download. These are validation diagnostics for one seed. The final test evaluator is not called. No conclusion about improvement over all comparators follows from these runs.

**Continuation now verified:** both runs reached epoch 10 with 218 steps per epoch, graph refresh and validation at epochs 5 and 10. The combined ZIP and both checkpoint hashes passed, and the epoch-1–5 histories match the verified originals. A verified copy is in `project_archive/track_b/track_b_continue_all_backups.zip`; reports are in `outputs/track_b/verified_continue`. At epoch 10, on the same 300 validation users, NDCG@20 was 0.0036332042 for base and 0.0036258307 for proposed (difference approximately −0.00000737). Validation MAE was 3.09727 versus 3.09546. This diagnostic does not establish the required overall improvement; no final test results were generated.
