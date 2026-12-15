# PDDSR specification, verified before model authoring

Source: local ResearchPaper.pdf, 22 pages, DOI 10.3390/info17050473, Li, Li,
Zeng and Zhuo, Information 17(5), 473, published 12 May 2026. All pages were
extracted and read, including references and availability statements. Methods
pp. 6-11 and metrics/tables pp. 12-15 were rendered and visually checked.
Searchable text is in reference/page_01.txt through page_22.txt. The PDF is
complete through references and publisher disclaimer; no partial-preview marker.
Publisher identity corroborated at https://www.mdpi.com/2078-2489/17/5/473.
Search for exact title plus code/GitHub found no verified author-linked source.
No supplement/code link is specified in the local paper; no official commit or
license can be attributed. This is a reconstruction, never official code.

Notation: M users, N items, E training rating rows, S unique directed supplied
social edges, d=8. IDs are dataset-local compact integers. All learned quantities
are separate for Ciao and Epinions. Statistics and histories use TRAIN ONLY.

| Source | Definition and tensors | Fixed/learned; behavior; specification gaps | Planned code |
|---|---|---|---|
| p.5 Eq.1 | T_if=1+number of co-rated items with abs(r_ik-r_fk)<=delta; scalar | fixed conceptual metric, baseline 1 for empty intersection; delta and repeated-rating interpretation unreported; p.8 explicitly replaces direct computation by learned approximation | models/components.py:behavioral_consistency (diagnostic only) |
| p.6 Eq.2 | bar_r=ceil(abs(r_ij-A(item_j))); E categorical indices | fixed training-only mean, learned bias lookup [6,d] for raw 0-5; ABSOLUTE difference, not signed centering | data/prepare.py; models/pddsr.py |
| p.7 Eq.3 | x_il=MLP(concat(item_embedding,bias_embedding)); [E,2d]->[E,d] | learned user interaction MLP; depth/width not reported | models/pddsr.py:interaction_offsets |
| p.7 Eq.4 | w2 ReLU(W1[x,e_u]+b1)+b2, history softmax | learned attention [2d]->[d]->scalar; normalized per target user | models/components.py:AttentionPool |
| p.7 Eq.5 | hR_u=tanh(W sum_l attention*x+b); [M,d] | learned W,b; computed from complete train rows at training and inference | models/pddsr.py:interaction_offsets |
| p.7 Eq.6 | tilde_r=ceil(abs(r_ij-A(user_i))); [E] | fixed train means; separate learned lookup chosen | data/prepare.py |
| p.7 Eq.7 | y_jn=MLP([user_embedding,bias_embedding]); [E,2d]->[E,d] | item MLP learned separately from Eq.3 | models/pddsr.py:item_offsets |
| pp.7-8 Eqs.8-9 | two-layer ReLU attention, softmax per item, tanh affine weighted sum | all learned, complete historical users; hidden widths unspecified | models/pddsr.py:item_offsets |
| p.8 Eqs.10-12 | attention([hR_friend,e_target]), softmax over outgoing neighbors, hS=tanh(W sum attention*hR_friend+b) | learned social branch on retained directed graph; no added reverse edges/self-loops; graph orientation not explicitly described by paper | models/pddsr.py:user_offsets |
| p.8 Eq.13 | h_u=sigma(W[hR,hS]+b); [M,2d]->[M,d] | learned; sigma interpreted sigmoid (undefined in paper); empty branch zero before affine | models/pddsr.py:user_offsets |
| p.8 Eq.14 | confidence=T(SL(item histories of u) concat SL(item histories of f)); scalar per directed pair | learned Transformer approximation of Eq.1, no Eq.1 label supervision specified; SL, Transformer architecture, positions/pooling/readout unspecified | models/confidence.py |
| p.9 Eq.15 | eta=0 if original outgoing d_u<5, otherwise [ [log10(d_u)] ]^gamma * H | fixed topology rule; printed ordinary square brackets interpreted grouping, NOT an explicitly defined floor/ceiling. gamma=.5,H=.02; conversion of ratio to edge count unspecified | models/components.py:denoise |
| p.9 Eq.16 | q_new=beta*q_old+(1-beta)*q_current every D=5 epochs | detached cached [S] logits, beta=.5 chosen; initialization q_old at epoch zero, not zero vector; no gradient through historical topology | training/runner.py:refresh |
| p.9 Eq.17 | rP=W sigma(W2 sigma(W1[h_u,h_v]+b1)+b2) | learned three affine layers, final has no printed bias, hidden d and sigmoid chosen | models/pddsr.py:score |
| p.9 Eq.18 | rhat=c/2*(A_u+A_v)+rP | c=1 suggested by sensitivity, fixed training means at inference; no clipping stated | models/pddsr.py:score |
| pp.9-10 Eqs.19-21 | alpha*sum(softplus(-q_pos)+softplus(q_neg))+(1-alpha)*sum(softplus(-(rhat_pos-rhat_neg))) | BCE on observed vs unobserved social pairs, BPR on observed vs unobserved item pairs; alpha=.5; no MSE or extra regularizer; sample ratios/distribution unreported | training/runner.py |
| p.10 Algorithm 1 | update model, then refresh/smooth confidence, degree rule, sort/drop low-confidence friends | prose p.9 specifies epoch frequency (pseudocode batch/epoch nesting inconsistent); refresh after epoch 5,10,... | training/runner.py |
| p.11 Table 2 | Ciao 7317/104975/283319/111781, Epinions 18088/261649/764352/355813 users/items/ratings/social relations | no cleaning recipe or released split supplied; raw reconstruction differs | data/audit.py; data/prepare.py |
| pp.11-12 Eqs.22-27 | rating micro MAE/RMSE; recall, precision, MAP; two NDCG interpretations | one case per held-out row plus 99 distinct negatives, no >=4 threshold reported; see metric inconsistency derivation | evaluation/metrics.py |
| p.13 settings | random 80/10/10, batch1024,d8,epsilon5,H.02; gamma{.2,.5,2,3}, alpha{0,.1,.3,.5,.7,.9,1}, c{0,.2,...,1.6}; default uniform initialization | no seed, optimizer, learning rate, epoch cap, dropout or complete initialization bounds; PyTorch Embedding default is normal, conflicting with blanket uniform statement | configs/*.yaml |
| pp.17-19 | runtime five seeds; early stop after 10 epochs without validation NDCG improvement; sensitivity gamma .5,alpha .5,c near1 | five seeds explicitly apply to runtime study; main-table repetitions not stated. K of selection NDCG not stated. Sensitivity settings not an explicit frozen main-table config | training/runner.py |

Ablations pp.16-17 remove debiasing, pruning or BCE separately; they are evidence
for required baseline components, not requested additional experiments. Runtime
Figure 4 is graphical; do not fabricate exact timings from bars. Paper describes
Python3.7/PyTorch1.13.1/V100/256GB RAM, whereas this host has CPU PyTorch2.13.

Frozen reconstruction before experiments: standard single-positive NDCG@10 on
ALL validation rows for checkpoint selection; patience10, cap100, Adam lr.001,
one declared reconstruction seed42, no tuning by test or published-score proximity.
Sensitivity-favored gamma=.5, alpha=.5,c=1 used for both datasets, with their
provenance distinguished from confirmed main-table settings. No extension.
