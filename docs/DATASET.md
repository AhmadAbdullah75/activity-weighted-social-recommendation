# Dataset access and preparation

The final comparison uses public Ciao rating/trust data from the MSU trust-data resources: https://www.cse.msu.edu/~tangjili/trust.html . Source availability may change. Obtain the original files from their publisher and respect its terms. Do not substitute a differently preprocessed dataset silently.

Place the original `rating.mat` and `trustnetwork.mat` in `Dataset/ciao/`. `reference/portable_inputs.json` records the exact input hashes expected by `pddsr_track_b.data.prepare`. Raw data are excluded from Git. Earlier Epinions work belongs to a separate reconstruction track, not final confirmation of the revised method.

Preparation removes 34 zero ratings and averages repeated valid user/item pairs (1,433 excess occurrences). The final data have 282,619 unique pairs, 7,375 users, 105,096 items and 111,781 directed trust edges. Trust direction stays unchanged.

Run `python -m pddsr_track_b.data --root .` after installing the package. It prepares the three development splits. The frozen final input packages include the separately fixed seed-271828 split and common arrays, with manifests and hashes, for the exact cloud notebooks. They include prepared data and should remain subject to the source dataset's access terms.

Split 271828 contains 222,963 training, 26,371 validation and 33,285 test pairs. Evaluation uses rating >= 4 targets whose items appear in training. There are 6,330 eligible test users. Candidate masks remove all known rated items and restore the current relevant warm targets. This is a retrospective/transductive evaluation. Do not interpret it as future-time deployment testing.

`docs/dataset_reconciliation.md` preserves the historical raw-row audit and its different Track A policy. The final cleaned-pair rules are implemented in `src/pddsr_track_b/data.py`.
