# Track B comparison methods

Use the verified Ciao pair splits for seeds 42, 2026 and 3027 for final model comparisons. Keep pair splits, training-only inputs, catalogue masks and relevant targets identical within each seed. The confirmation runs used activity-balanced 300-user validation subsets. The comparator pilot uses all eligible validation users and should be compared only against results on the same validation population. Full-catalogue user-macro NDCG@20 is the primary validation measure for the Ciao study. No Track B test scores have been used for model choices.

## SVD++ implementation and timing pilot

PDDSR §5.1.3 labels this comparator FunkSVD, describes implicit feedback, and points to Koren's 2008 paper. This implementation follows the SVD++ predictor in Koren §4, Eq. (15). Its displayed name is **SVD++ (PDDSR’s FunkSVD comparator)**. The original Funk account and Koren's SVD++ are distinct specifications. [PDDSR §5.1.3](https://www.mdpi.com/2078-2489/17/5/473) · [Koren (2008)](https://www.cs.cornell.edu/courses/cs6241/2020sp/readings/Koren-2008-Factorization.pdf) · [Funk (2006)](https://sifter.org/simon/journal/20061211.html)

Prediction is the training global mean plus a learned user bias and item bias, plus the dot product of the item vector and the user vector augmented by the normalized sum of vectors for the user's complete training history. The normalization is one divided by the square root of the number of training items. Empty histories contribute zero. Training minimizes half mean squared error on observed training pairs with L2 weight decay using minibatch SGD. The pilot uses 8 factors, batch size 1024, step size 0.005 and weight decay 0.02. Those are project pilot choices. Cold effects are initialized to zero and receive no training gradient. Ranking uses the raw score and the shared evaluator. Rating errors also use raw scores on all validation rating pairs, including cold items.

Run three complete epochs on seed 42. Each epoch trains on 222,963 pairs, ranks 5,670 eligible validation users on their full catalogues and measures rating error on 26,371 pairs. The highest validation NDCG@20 is selected and an exact tie keeps the earlier epoch. The cap of three is for timing and checkpoint testing. Final epoch budgets and any comparable tuning budgets remain open until additional methods and full-population PDDSR evaluation are profiled. The pilot preserves a resumable checkpoint and the selected validation report in each ZIP. Neither Track A nor existing PDDSR/sweep packages are modified.

- Notebook `outputs/track_b/cloud/track_b_ciao_svdpp_pilot.ipynb`.
- Input `outputs/track_b/cloud/pddsr_track_b_svdpp_pilot.zip`. Includes source and prepared seed-42 Ciao arrays. No separate data or checkpoint upload on a fresh run.
- Colab workflow. Select a T4, run the first setup cell, upload the new ZIP when prompted, run the second setup cell, then skip recovery. Run the first epoch and its separate download cell. Wait for `track_b_svdpp_seed42_epoch1.zip` to finish downloading. Repeat for epochs 2 and 3. On Kaggle attach the input as a private dataset and download the backups from Output. Resume by restoring your own ZIP in the same recorded runtime environment.

Local verification passed. The suite ran 47 tests successfully with one skip. A fresh extraction passed its 38 file hashes, a one-batch CPU resume through epoch two, and a separate complete CPU epoch with all 222,963 training pairs and 5,670 eligible validation users. The full CPU epoch took about 8 seconds to train and 243 seconds to validate on the local machine. A mocked Colab session checked setup and all three download requests.

The Colab T4 timing pilot completed all three epochs. Training took 1.88, 1.02 and 1.06 seconds; full validation took 111.73, 111.15 and 110.85 seconds. Peak allocated CUDA memory was 29.95 MiB. Epoch 1 was selected by validation NDCG@20 (0.000065282). The three backups in `project_archive/track_b/svdpp_pilot` passed hash, checkpoint binding, epoch history and full validation checks. The measured report is `outputs/track_b/verified_comparisons/svdpp_seed42_pilot.json`.

## NeuMF implementation and timing pilot

NeuMF combines the elementwise interaction of one set of user and item embeddings with a ReLU network on a separate set. The final linear layer produces a logit, whose sigmoid is an interaction probability. The pilot follows the randomly initialized version from the paper (§3.4 and §4.2.1), with eight output factors, Adam at 0.001, batches of up to 1,024 positive pairs, and four uniform negative draws per positive. [He et al., Neural Collaborative Filtering](https://arxiv.org/html/1708.05031)

Every observed training pair is a positive for this implicit-feedback model, regardless of rating value. Negatives are drawn with replacement from the training item catalogue, excluding the user's training pairs only. Held-out interactions are used only by the shared evaluator. Ranking uses logits, which have the same ordering as their probabilities in exact arithmetic. NeuMF's scores are interaction probabilities, so rating MAE and RMSE do not apply to this implementation.

The pilot trains three complete epochs on seed 42, each on 222,963 positive pairs and 891,852 sampled negatives. Each epoch ranks all 5,670 eligible validation users against their full eligible catalogues. Checkpoint selection uses validation NDCG@20 and retains the earlier epoch in an exact tie. The three-epoch budget is for timing, and no test evaluation is performed.

- Notebook `outputs/track_b/cloud/track_b_ciao_neumf_pilot.ipynb`.
- Input `outputs/track_b/cloud/pddsr_track_b_neumf_pilot.zip`. Includes prepared data, split and source. No separate dataset or checkpoint upload for a fresh run.
- Run both setup cells, upload the new ZIP when prompted, and skip recovery on a fresh start. Run each of the three epoch cells separately, followed by its download cell. On Kaggle attach the input ZIP as a private dataset and download the epoch backups from Output. Resume with your own saved ZIP in the same recorded environment.

Local verification passed with 48 tests and one skip. A fresh extraction completed one full CPU epoch and all-user validation. A separate two-epoch CPU restart check produced identical weights to the uninterrupted diagnostic. The notebook setup and all three download requests passed local simulation.

### Colab Run all option

Open `outputs/track_b/cloud/track_b_ciao_neumf_run_all.ipynb` with a T4 and click **Run all**. Authorize Google Drive when prompted. The first run asks for the same NeuMF input ZIP and saves a verified copy in **My Drive → PDDSR_backups → track_b_neumf_seed42**. Each completed epoch is saved and hash-checked in that folder before the next epoch starts. The browser download is requested once, for epoch 3. After a disconnect, use the same environment and **Run all** again. The newest Drive ZIP is checked and restored automatically. To resume a manual run, put its latest backup ZIP in that same folder first, with its original filename.

The Run all notebook completed three epochs on a Tesla T4 and reported three hash-verified Drive saves. The downloaded epoch-3 archive matched the Colab SHA-256, its checkpoint loaded locally, and its logs confirmed the full training and validation populations for each epoch. Training took 7.01, 3.36 and 3.58 seconds; validation took 147.70, 144.64 and 145.16 seconds. Peak allocated CUDA memory was 82.43 MiB. Epoch 1 had the highest validation NDCG@20 (0.02878136). The final backup is in `project_archive/track_b/neumf_pilot`; the measured report is `outputs/track_b/verified_comparisons/neumf_seed42_pilot.json`.

## LightGCN implementation and timing pilot

LightGCN builds a bipartite graph from training pairs only. It uses undirected user–item edges, symmetric inverse-square-root degree normalization and the mean of the initial embedding and three propagation layers. It ranks by a dot product. The pilot uses 8 factors, Adam at 0.001, batches of up to 2,048 positive pairs and one uniform negative per pair, excluding the user's training items. Train against mean BPR loss plus sampled initial-embedding L2 regularization with coefficient 0.0001. These are pilot choices. Every observed training pair is positive, irrespective of rating. Rating error metrics do not apply to this ranking-only model. [He et al., LightGCN](https://arxiv.org/html/2002.02126)

The three-epoch seed-42 pilot uses all 222,963 training pairs and 5,670 eligible validation users each epoch. It selects the highest full-catalogue NDCG@20, breaking exact ties in favor of the earlier epoch. The notebook checks sparse propagation and backpropagation on CUDA before the pilot, saves hash-verified epoch ZIPs to Drive, and resumes from the latest saved epoch. Use `outputs/track_b/cloud/track_b_ciao_lightgcn_run_all.ipynb` with `pddsr_track_b_lightgcn_pilot.zip`. The Drive folder is **My Drive → PDDSR_backups → track_b_lightgcn_seed42**. The notebook requests the epoch-3 download once.

The local suite reported 49 passed and one skipped. A fresh extraction verified all 40 input hashes and completed a CPU epoch with all training pairs and validation users. A two-epoch CPU diagnostic reproduced identical model weights after restarting. The automated Drive recovery flow passed a simulated interruption.

Colab completed all three epochs on a Tesla T4. Training took 2.71, 2.09 and 2.82 seconds; full validation took 99.80, 99.67 and 100.57 seconds. Peak allocated CUDA memory was 70.02 MiB. Validation NDCG@20 was 0.03019784, 0.03036703 and 0.03050625, selecting epoch 3. The downloaded archive matched Colab's SHA-256. Its checkpoint, full-population validation and code/data binding were verified locally. The archive is in `project_archive/track_b/lightgcn_pilot` and the measured report is `outputs/track_b/verified_comparisons/lightgcn_seed42_pilot.json`.

## TrustMF implementation and timing pilot

The base paper describes Yang et al.'s directed truster and trustee models in §5.1.3 but points there to Guo et al.'s TrustSVD. We follow the described and named TrustMF comparator using Yang et al.'s journal equations (4)–(6). Train two independent rating models, one with outgoing trust factors as its user representation and one with incoming trust factors. Both branches score the observed directed links using the dot product of a source truster and a target trustee. The final rating is five times the sigmoid of the mean of the two rating logits. [PDDSR §5.1.3 and references 6 and 10](https://www.mdpi.com/2078-2489/17/5/473) · [Yang et al., TrustMF](https://doi.org/10.1109/TPAMI.2016.2605085)

The pilot uses minibatch Adam at 0.01, eight factors and up to 1,024 rating pairs per batch. Ratings are divided by five in the training objective. The unweighted Ciao graph supplies a target of one for every observed link. Independently shuffle the rating pairs and directed trust edges each epoch, using every observation once. Minimize the sum of the two branches' squared normalized rating and trust errors with trust weight 1.0. Repeating the L2 term for the vectors involved in each rating and each trust edge gives the count-weighted penalty in the full objective, with coefficient 0.001. The batch objective divides by twice its rating count. Optimizer, initialization and batching are project pilot choices. Zero item factors give held-out-only items a 2.5 fallback for rating evaluation. Ranking and rating error use the fused rating score.

The three-epoch seed-42 pilot validates all 5,670 eligible ranking users and 26,371 rating pairs each epoch. It applies the existing full-catalogue NDCG@20 selection rule and saves a hash-verified ZIP for each epoch to Drive. Open `outputs/track_b/cloud/track_b_ciao_trustmf_run_all.ipynb` with a T4, select **Run all**, and upload `pddsr_track_b_trustmf_pilot.zip` when asked. All backups go to **My Drive → PDDSR_backups → track_b_trustmf_seed42**. The notebook requests the epoch-3 ZIP download. The pilot has no test evaluation.

Local verification passed. The test suite reported 50 passed and one skipped. A fresh extraction checked 41 input files and ran a full CPU epoch with 222,963 ratings and 111,781 directed links, followed by full validation. The two-epoch CPU restart diagnostic matched uninterrupted weights exactly. The notebook's Drive backup, retry and final download flow passed a simulated interruption.

The downloaded TrustMF archive contains three completed Tesla T4 epochs. Its internal checkpoint hash, code and data binding, per-epoch training and validation counts and checkpoint selection passed local verification. Epoch 1 had the highest validation NDCG@20 (0.00715022). Training took 1–4 seconds per epoch and all-user validation took 120–122 seconds. The archived download and its locally computed SHA-256 are in `project_archive/track_b/trustmf_pilot`; the measured report is `outputs/track_b/verified_comparisons/trustmf_seed42_pilot.json`.

## GraphRec implementation and timing pilot

GraphRec learns rating-aware messages and attention over each user's training items and each item's training users. It aggregates item-space user representations over the full outgoing trust neighborhood before combining the two user representations and predicting ratings with an MLP. The implementation follows the social aggregation defined in the paper. The author's code also includes a faster option using raw neighbor embeddings. [Fan et al., GraphRec, §2](https://arxiv.org/html/1902.07243) · [Author social aggregator](https://github.com/wenqifan03/GraphRec-WWW19/blob/master/Social_Aggregators.py)

Fractional training pair means interpolate adjacent star-opinion embeddings. This is the adaptation to cleaned Ciao. Rating prediction uses squared error and RMSprop. Pilot choices are eight factors, dropout 0.2, up to 512 training pairs per batch and learning rate 0.001. Every selected node uses its complete neighborhood, including original directed social links. Final user and item representations are cached within a validation pass to avoid repeatedly aggregating the same neighborhoods.

Run `outputs/track_b/cloud/track_b_ciao_graphrec_run_all.ipynb` with `pddsr_track_b_graphrec_pilot.zip`. In Colab, use T4 and follow the Drive prompt. In Kaggle, import the notebook, attach the ZIP as a private input and enable a GPU before running. Both modes save after each epoch. In Kaggle, download `track_b_graphrec_seed42_epoch3.zip` from **Output → track_b_graphrec_seed42** or save the notebook output before ending the session. The study can run alongside TrustMF because each has independent weights and output directories.

The local suite reported 52 passed and one skip. A fresh package extraction completed one CPU epoch over all 222,963 training pairs, 5,670 ranking users and 26,371 validation ratings. A two-epoch CPU diagnostic reproduced the validation ranking metrics after restart and weights agreed within `atol=1e-6, rtol=1e-5`. Bitwise equivalence was not established. The generated notebook was tested with a simulated Colab upload and both Kaggle input layouts (direct ZIP and extracted input), including saving all three epoch files and skipping completed epochs on rerun.

The Colab pilot completed all three epochs on a Tesla T4. Training took 9.36, 7.22 and 7.87 seconds. Full validation took 114.06, 114.49 and 118.14 seconds, with peak allocated CUDA memory of 111.48 MiB. Validation NDCG@20 was zero in all three epochs, so the earliest-tie rule selected epoch 1. Its validation MAE was 1.63465 and RMSE was 2.02344. The downloaded epoch-3 backup matched Colab's SHA-256 and passed the checkpoint, input identity, and full validation checks. See `project_archive/track_b/graphrec_pilot` and `outputs/track_b/verified_comparisons/graphrec_seed42_pilot.json`.

## DiffNet++ implementation and timing pilot

Use the feature-free variant because the shared Ciao inputs supply ratings and directed trust links. Each of two layers independently attends to outgoing trust neighbors and positive item neighbors for the user, and to positive user neighbors for the item. User channel attention mixes the social and interest summaries before a residual addition. Item diffusion adds its attentive user summary. The final score is a dot product of concatenated embeddings from layers 0–2. All edges in each graph are used for each propagation. Sparse edge lists and grouped reductions avoid materializing dense attention matrices. [Wu et al., DiffNet++, §§III–IV](https://arxiv.org/html/2002.00844) · [Author implementation](https://github.com/PeiJieSun/diffnet)

The original rating conversion `rating > 3` applies to training pairs for positive edges and BPR samples. Low-rated training pairs are excluded from the positive graph, and all known training pairs are excluded from the uniform negative draw. They remain available to the shared evaluation mask. The common warm-item catalogue, 5,670 eligible validation users, and validation relevance threshold of at least 4 remain those of Track B. The pilot uses 8 factors, Adam at 0.001, at most 8,192 positive pairs per update, one negative per positive and L2 coefficient 0.0001 on model parameters. The graph operation processes edges only, without sampling neighbor lists. Ranking scores have no rating interpretation, so MAE and RMSE are omitted.

The seed-42 pilot uses three complete epochs and selects by full validation NDCG@20. The automated notebook checks CUDA attention forward and backward before training and saves after each epoch. Use `outputs/track_b/cloud/track_b_ciao_diffnetpp_run_all.ipynb` with `pddsr_track_b_diffnetpp_pilot.zip`. In Colab authorize Drive and upload the ZIP when prompted. Backups go to **My Drive → PDDSR_backups → track_b_diffnetpp_seed42**. On Kaggle attach the ZIP as a private input and download the epoch-3 backup from **Output → track_b_diffnetpp_seed42** after **Run all**. GraphRec and DiffNet++ use separate checkpoints and can run concurrently.

The local suite reported 53 passed and one skip. A fresh package extraction verified 43 files, then completed all 178,446 positive training pairs and full validation on 5,670 users in a CPU epoch. A separate two-epoch CPU restart reproduced the validation metrics and matched weights within `atol=1e-6, rtol=1e-5`. Simulated Colab and Kaggle workflows recovered from one interrupted epoch and saved the final backup.

The Colab Tesla T4 pilot completed all three epochs. Training took 1.74, 1.40 and 1.46 seconds. Full validation took 91.00, 91.68 and 88.19 seconds. Peak allocated CUDA memory was 221.89 MiB. Epoch 3 had the highest validation NDCG@20 (0.00588910). The final download matched Colab's SHA-256 and passed checkpoint, source, data and full validation checks. See `project_archive/track_b/diffnetpp_pilot` and `outputs/track_b/verified_comparisons/diffnetpp_seed42_pilot.json`.

## Remaining work

The [final comparator training notebook and frozen settings](track_b_final_comparators.md) are ready for the 18 method–split runs. This notebook trains and selects on validation. The separate final test pipeline is pending.

| Work | Status |
|---|---|
| Raw-row reconstruction on Ciao and Epinions | Completed in Track A |
| Paired retention confirmation across 2026 and 3027 | Completed; tie and a small absolute gain on the validation subsets |
| SVD++ | Implementation and three-epoch T4 timing pilot verified; final runs pending |
| NeuMF | Implementation and three-epoch T4 Run all pilot verified; final runs pending |
| LightGCN | Implementation and three-epoch T4 Run all pilot verified; final runs pending |
| TrustMF | Implementation and three-epoch T4 Run all pilot verified; final runs pending |
| GraphRec | Implementation and three-epoch T4 Run all pilot verified; final runs pending |
| DiffNet++ | Implementation and three-epoch T4 Run all pilot verified; final runs pending |
| Full-population validation of matched PDDSR and proposed variants, controls and robustness | Fixed epoch-15 base and activity rescoring verified on all three splits. Final runs and controls pending. [Full validation protocol and results](track_b_full_validation.md) |
| Phase 1 rating-only matrix factorization | Implemented for all three splits with the common validation and stopping rules. [Rating-only baseline](track_b_rating_mf.md) |
| Final selected-checkpoint tests and paired comparisons | Pending; run after settings are frozen; report any overall performance losses |
| IEEE paper, editable Overleaf sources, slides, submission reports | Pending; use measured outputs and the instructor's requirements |
