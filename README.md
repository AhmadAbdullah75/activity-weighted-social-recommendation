# Activity-Weighted Social Recommendation

Activity-weighted friend-item memory added to a trained DiffNet++ recommender, evaluated against a documented PDDSR reconstruction and six implemented baseline methods.

**Authors:** Ahmad Abdullah (23F-3027) and Muhammad Mubeen (23F-3055), BS Software Engineering, FAST University.

## Method

DiffNet++ supplies learned candidate scores. For each directed friend, we record items rated at least 4 in training. Each contribution has weight `1 / sqrt(5 + friend_training_activity)`. Contributions from friends add together. We normalize the resulting candidate memory by its largest eligible value and add `2 * std(candidate_scores) * normalized_memory` to the DiffNet++ scores. No additional trainable parameters are introduced. Memory construction and scoring still have a cost.

The implementation is in [`src/pddsr_revision/confirmation_v3.py`](src/pddsr_revision/confirmation_v3.py). Activity counts all unique training rating pairs. The native DiffNet++ positive-edge threshold is rating > 3, while memory likes and evaluation relevance use rating >= 4.

## Measured final results

One cleaned-Ciao split (seed 271828), all 6,330 eligible test users, shared eligible catalogue, validation-selected checkpoints. Higher is better.

| Method | Recall@20 | Precision@20 | MAP@20 | NDCG@20 |
|---|---:|---:|---:|---:|
| PDDSR reconstruction | 0.037985 | 0.005095 | 0.010435 | 0.020927 |
| SVD++ | 0.024175 | 0.003436 | 0.006858 | 0.013906 |
| NeuMF | 0.054492 | 0.008025 | 0.017647 | 0.032828 |
| LightGCN | 0.058378 | 0.008855 | 0.019846 | 0.036558 |
| TrustMF | 0.001485 | 0.000292 | 0.000197 | 0.000688 |
| GraphRec | 0.000053 | 0.000008 | 0.000006 | 0.000022 |
| DiffNet++ | 0.061210 | 0.008547 | 0.019279 | 0.036125 |
| Proposed memory | **0.064806** | **0.009258** | **0.021090** | **0.039216** |

NDCG@20 improves by 7.27% relative to LightGCN and 8.56% relative to DiffNet++ in this benchmark. All eight aggregate ranking point estimates exceed those of the seven compared configurations. These scores are ranking fractions, not classification accuracy percentages.

![Measured test NDCG@20](outputs/revision_v3/fresh_benchmark/test_ndcg20_comparison.png)

Full scores are in [`comparison.json`](outputs/revision_v3/fresh_benchmark/comparison.json). Extracted measured per-user predictions and summaries are under [`project_archive/track_b/revision_v3`](project_archive/track_b/revision_v3). These are original run outputs, not newly trained results. `ARTIFACTS_SHA256.json` identifies published files and checksums.

## Code structure

- `src/pddsr_reproduction/`: independent base-paper reconstruction, training and evaluation.
- `src/pddsr_comparisons/`: SVD++, NeuMF, LightGCN, TrustMF, GraphRec, DiffNet++, and an additional rating-MF reference.
- `src/pddsr_track_b/`: cleaned-pair preparation, shared ranking and earlier retention/control experiments.
- `src/pddsr_revision/`: revised methods and final confirmation/completion runners.
- `tests/`: small-graph model, metric, recovery and held-out isolation tests.
- `outputs/track_b/cloud/`: three final cloud notebooks and their original frozen input packages.
- `scripts/`: training helpers and result verification/analysis.

## Running

See [RUNNING.md](docs/RUNNING.md) for installation, tests, dataset preparation and Colab/Kaggle execution. The measured cloud runtime was Python 3.12.13, PyTorch 2.11.0+cu128, NumPy 2.0.2 and Tesla T4. CPU checks can run locally. Training the measured benchmark requires cloud GPU resources.

## Research history and limits

The first proposal retained more social links for users with few ratings. Its three development-split mean NDCG@20 was 0.015897 versus reconstructed PDDSR's 0.014896 and DiffNet++'s 0.034666. It did not outperform strong baselines. The original full comparison remains in `outputs/track_b/final_test/comparisons.json`. The final proposal therefore changes the scoring approach and uses DiffNet++ as its backbone; it is not a modified final PDDSR architecture.

PDDSR refers to our documented reconstruction, not verified author code or reproduced published scores. Development and final confirmation reuse the same Ciao data. The remaining four baselines and PDDSR completed after the first final-test inspection, with unchanged models/settings. The comparison was therefore staged, not entirely preregistered. The candidate mask uses retrospective all-known interaction exclusions. Cold-item targets are outside this ranking task. The binary memory control changes both weighting and support multiplicity, so it does not isolate an activity-weighting effect. Statistical intervals are exploratory, and social-user dependence limits inference. No calibrated rating improvement, universal superiority, or bitwise repeatability across fresh GPU training is claimed.

## Dataset and publications

Dataset source/access and preparation details: [DATASET.md](docs/DATASET.md). Raw datasets and model checkpoints are not published here. The two frozen cloud input ZIPs contain prepared Ciao inputs and source snapshots needed by the original notebooks. Their historical manifests remain unchanged.

Base paper: *Preference-Guided Debiasing and Denoising Social Recommendation*, Information (2026), DOI: https://doi.org/10.3390/info17050473.

DiffNet++: https://doi.org/10.1109/TKDE.2020.3048414. Other baseline source references are documented in the model modules and project specification. This repository does not grant rights to third-party datasets or papers.
