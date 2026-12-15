# Dataset reconciliation

The supplied files are preserved unchanged. No filter was invented to match Table2.

| Dataset/stage | Rating users | Items | Rating rows | Trust edge rows |
|---|---:|---:|---:|---:|
| Ciao paper Table2 p.11 |7317|104975|283319|111781|
| Epinions paper Table2 p.11 |18088|261649|764352|355813|
| ciao supplied raw |7375|105114|284086|111781|
| epinions supplied raw |22164|296277|922267|355754|

Ciao raw counts/columns/types agree with the previously audited release described
in the supplied handoff, but the prior ZIP hash is an archive hash, NOT a .mat hash.
The current release server timed out, so current official byte-level archive matching
was not completed. Ciao graph-user count7317 equals Table2 user count, but that
observation alone does not establish a rating-user filter. Epinions four-column data
have category IDs1..27 and ratings1..5; structural and published raw-count evidence
supports the interpretation user/product/category/rating. Epinions release identity
remains UNVERIFIED; filenames, sizes and ranges cannot establish provenance.

Ciao has34 zeros,652 identical full-row duplicates and1436 repeated-pair occurrences.
Epinions has6118 identical full-row duplicates,9826 repeated-pair occurrences,
27 duplicate trust edges and224 observed self-edges. The computational graph is
unique directed edges: Ciao111781, Epinions355727; no additional self-loops.
Rating rows are retained, including zero records, per explicit user approval.
The raw-row policy is an unmatched reconstruction; repeated pairs can leak across
row partitions. outputs/splits/<dataset>/manifest.json quantifies this.

All four exact hashes, bytes, shapes, variable names, raw MATLAB class metadata,
actual NumPy dtypes, finiteness, ranges, IDs/gaps and overlap are saved in
outputs/data_audit. whosmat reports MATLAB class double while loaded arrays are
int32/uint16; both observations are retained rather than conflated.
Cross-dataset loaded arrays differ, as do file hashes and shapes; datasets are not duplicates.

Reference attempts23 October2026: MSU trust.html, datasetcode/truststudy.htm,
datasetcode/README.txt timed out in web and local HTTP clients. No unrelated code
repository is called official PDDSR. Supporting primary research source for raw
Epinions counts/category context: https://scdm-shu.github.io/papers/2024-JIIS-DLREM.pdf
(Table1); it is a different method/preparation and is not proof of file equality.
Do not apply that paper's filters here.
