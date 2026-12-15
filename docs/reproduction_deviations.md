# Reconstruction choices and limits

Approved explicitly by the user in this chat on 23 October 2026. These are our
choices, NOT recovered author settings. Keep them identical across datasets.

Completion update, 5 November 2026: both frozen reconstruction runs and final
tests are complete. No calibration or grid search was performed, and no
post-test code/setting changes were made to the measured experiment. Historical
pre-training notes below describe the state when originally recorded; they do
not imply that training is still pending. See reproduction_status.md and
../outputs/final_report/replication_report.md for the current verified evidence.

| Missing/conflicting specification | Location | Chosen interpretation | Consequence |
|---|---|---|---|
| SL and Transformer internals, sequence order, pooling, scalar readout | p.8 Eq.14 | complete training histories sorted by compact item ID; one encoder layer, two heads, feedforward32, dropout0; sinusoidal positions; masked mean pooling; concatenate two encoded d-vectors then linear scalar head | unverified architecture; confidence/pruning can differ materially; all configurable |
| Is T applied to concatenated sequences or independently encoded summaries? | p.8 Eq.14 | shared per-user Transformer SL encoder and pair readout T | our interpretation, not exact formula recovery; no substitute overlap confidence |
| smoothing beta, initial state, gradients | p.9 Eq.16 | beta=.5, q_old epoch-zero predictions, q_new=.5*q_old+.5*q_current on original-edge logits [S]; update under no_grad, detach cache | well-defined convex smoothing with identical shape; no gradient across refreshes/top-k; BCE gradients through current confidence Transformer only |
| pruning degree/candidate source and restoration | pp.9-10 Eq.15/Algorithm1 | ORIGINAL unique outgoing degree and ORIGINAL candidate edges every fifth completed epoch, after optimizer updates; dropped edges CAN return | not cumulative pruning; state/checkpoint includes original graph, retained mask and smoothed logits |
| ratio integer rounding, ties | Eq.15/Algorithm1 | floor(eta*degree) edges removed, sort descending confidence then ascending friend ID | deterministic; configurable floor/ceil/nearest and restoration; no activity multiplier or neighbor floor |
| square brackets around log10 | p.9 Eq.15 visually checked at high resolution | ordinary repeated square brackets treated as grouping; no integer operator defined; log_operator configurable identity/floor/ceil | eta=log10(degree)^gamma*H at degree>=epsilon; do not claim author integer semantics; reject eta outside [0,1] instead of silently clipping |
| bias/interaction MLP widths, sigma, sharing | pp.6-9 Eqs.2-13,17 | separate bias tables, two-layer 2d->d->d ReLU MLPs; attention 2d->d->1 ReLU; sigma=sigmoid; predictor2d->d->d->1 sigmoid hidden layers, no final bias | capacity/activations not fully specified |
| initialization | p.13 | all trainable tensors uniform[-1/sqrt(fan_in),+1/sqrt(fan_in)] (vectors use numel); normalization scale1/bias0 | blanket paper 'default uniform' is not PyTorch Embedding default; explicit uniform reconstruction |
| negative ratios, loss scaling | p.10 Eqs.19-21; p.19 sensitivity caveat | one uniform training-item negative per rating, one uniform unobserved-user negative per social positive; equal rating/social batch counts; summed BCE and BPR | relative scale depends on sample counts; no independent averaging of BCE classes; no added MSE/weight decay |
| sampling exclusions | p.10 | TRAIN histories only for training-item exclusions, original unique social graph for social exclusions; self not sampled as a social negative | no held-out labels enter optimization or confidence; some future positives may be sampled during training, consistent with unavailable labels |
| optimizer and stopping | pp.13,17 | Adam .001, no decay, cap100, patience10 by validation standard NDCG@10 | optimizer/lr/cap and selection K ours; paper explicitly gives patience10 in runtime study |
| main-table selected hyperparameters | pp.18-19 | gamma=.5,alpha=.5,c=1 sensitivity-favored; frozen without test tuning | not verified exact main-table configuration; no validation grid search completed yet |
| split, seed, repetition | p.13 | NumPy default_rng(42) row permutation, floor(.8*n), floor(.1*n), remainder test; seed42 for training/candidates separately; one reconstruction run policy | not author split; repeated pairs may cross partitions; no significance claim |
| raw preparation differs from Table2 | p.11 | retain ALL rating rows, including34 Ciao zeros; unique directed social edges, retain supplied self-links | approved raw-data experiment is NOT paper-matched; zero ratings are not called valid preferences; Epinions removes27 duplicate trust occurrences computationally |
| every held-out row positive, repeats | p.12 protocol | one case for each held-out interaction incl low/zero ratings; repeated rows yield repeated cases and weight | explicit implicit-feedback assumption; zero rating case counts/split allocations saved |
| candidate universe, cold start, averaging | p.12 | negatives: distinct training-catalogue items excluding ALL user's known items (evaluation-only exclusion); held-out positive inserted even if cold; include all cases when99 negatives available; case-macro average | user-macro formula vs per-interaction evaluation prose unresolved; prolific users/repeated rows weighted more; cold user/item counts and exclusions reported |
| empty histories/items/social branch | Eqs.5,9,12,18 | zero aggregate before affine/tanh; missing mean global TRAIN mean; confidence empty history zero vector | engineering cold-start fallback; no dropping cold targets |
| rating clipping | p.11 maximum-error assertion vs unbounded Eq.17 | no clipping | outputs can exceed0-5; the asserted max error4 does not follow mathematically |
| NDCG definition conflict | p.12 Eq.25 vs protocol; p.14 Table5 | report standard and literal separately; preregister standard@10 for selection | standard is NOT paper's verified implementation; Table5 numerical comparability uncertain; see derivation below |
| hardware/software | p.13 | development/diagnostics: Windows CPU torch2.13; measured GPU runs: Colab/Kaggle T4, Python3.12.13, torch2.11.0+cu128 | different from paper V100/Python3.7/torch1.13.1; cross-host bitwise identity not guaranteed; completed runs separately verified |
| release provenance | p.20 availability | local files unchanged, exact hashes audited; MSU endpoints time out; Epinions four-column schema structurally consistent | Epinions release identity unverified; no byte-level official archive equality claimed |

## NDCG inconsistency: visual derivation

Visually checked the full page12, including definitions, equations and final
testItems paragraph, and full Table5 on page14. Eq.25 literally defines
IDCG@K=sum(j=1..K)1/log2(j+1). With ONE positive in100 candidates and binary
rel_j in{0,1}, DCG@K is zero when its rank r>K, otherwise1/log2(r+1).
Thus literal NDCG@K <=1/Z_K, Z_10=4.543559338, Z_20=7.040268382:
ceilings .22009177 and .14204004. Table5 PDDSR reports Ciao .9184/.9274
and Epinions .8883/.8965, exceeding those ceilings. An average cannot exceed
the per-case maximum. This confirms a conflict under the printed binary,
single-positive interpretation. Graded relevance would change the premise,
but the article does not specify graded gains for its one-positive cases.
Do not silently introduce them to force agreement.

Standard single-positive NDCG uses IDCG=1, so hit/log2(r+1). Both outputs
are saved and independently tested. Standard selection NDCG@10 is fixed before
any experiment. MAP@K=hit/r, Recall@K=hit, Precision@K=hit/K, hence
Recall=K*Precision under identical case weighting. Table4/6 rounding is broadly
consistent with this for PDDSR. Precision@10 and MAP@10 are NOT published in
the main tables; comparison records mark them unavailable.

## Data-policy approval

The user explicitly approved raw rows, row splits, computational edge
deduplication with observed self-links retained, complete histories, one case
per held-out row, training-catalogue negatives, and evaluation-only all-known
exclusions. Never reuse this preparation under a cleaned/paper-matched label.

## Run invalidation log

Historical note from before training: no final test runs existed then. Initial audit stopped on the Epinions four-column
schema by design; it was extended with an explicit dataset-specific schema.
No existing data were modified.

The first candidate unit test used a synthetic training catalogue too small for
99 negatives and could pass vacuously. Fixed the synthetic fixture (384 rows,
300 item-ID slots) and required nonempty cases. Final tests also validate every
real saved case. Earlier192-row synthetic smoke logs were superseded by the
384-row smoke rerun; neither is a final experiment. No final result was affected.

Compact ID mappings use raw observed IDs (including held-out-only item IDs and
static trust-only users), never held-out rating values as model features. The
negative catalogue is restricted to items with training rows. This is a declared
transductive mapping choice with explicit cold-item fallback, not cold-item removal.

## Split index serialization portability correction

A remote Python3.12/NumPy1.26 run stopped at ciao/train reference verification.
The Windows reference stores split indices as int32; NumPy1.x platform-default
integer widths differ on64-bit Linux. Local verification using explicit int64
permutation inputs produced IDENTICAL row sequences for both full datasets.
split_rows now explicitly serializes int32 indices, preserving every reference
value/order. No seed, allocation, population or mathematical operation changed.
This was a portability bug in our code, not a scientific ambiguity in the paper.
The original fresh-environment checks ran on Windows and did not establish
Linux execution success; the remote failure demonstrated that limitation.

scripts/repair_split_index_portability.py is a guarded repair for an existing
extraction: it requires all six saved train/validation/test sequences to match
the original reference after a lossless cast BEFORE changing the source. Then
rerun Cell4 to regenerate consistent split/candidate serialization and IDs.
Do not skip verification or overwrite reference hashes to accept a mismatch.
The in-session source patch changes its source hash; run CUDA preflight only
after the repair and successful artifact verification. At the time of this
repair, no completed final training/evaluation existed to invalidate. Keep the old ZIP for provenance;
do not rerun Cell1 over a patched extraction from that old ZIP.
