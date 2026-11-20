# Fixed PARE protocol

## Benchmarks and partitions

The main article evaluates sarcasm on MUStARD and MUStARD++, then extends the
same method to Chinese sentiment on CH-SIMS. UR-FUNNY humor detection is in the
supplement. The two sarcasm corpora share ancestry and are evaluated separately.

Original MUStARD uses the released five speaker-dependent outer folds, each
with 138 held-out targets. Within the 552-target outer training pool, stratified
splitting with seed `142 + fold` reserves 83 validation targets, leaving 469
for training. MUStARD++ uses the registered 1202-target utterance-stratified
five-fold split (shuffle seed 42). Both use target utterances only. Each seed's
held-out predictions are concatenated across folds before scoring.

## Neural proposal

Private width 96; each pair map outputs 48 coordinates; the stacked 144-vector
is projected to 16 dimensions using the reduced QR factor of a learned matrix.
AV temporal encoders use kernel-3 convolutions. PLIF adapters use up to eight
ordered valid-frame bins, channel-wise time constants initialized to 10,
threshold 1, subtractive reset, ATan surrogate, and residual scale 0.1. The
relational and temporal readouts are averaged before bounding.

AdamW: learning rate 0.0003, weight decay 0.001; batch size 128; 30 epochs;
dropout 0.4; gradient norm clip 1; TF32 disabled. Task loss is BCE on logits
for sarcasm/humor and L1 for CH-SIMS. Auxiliary unimodal and branch losses each
have weight 0.1. Clean and AV-Gaussian-perturbed losses (sigma 0.1) are averaged
with matching dropout RNG states. Relation separation has weight 0.05.

Classification checkpoints maximize validation macro F1, with lower MAE as the
tie-breaker. CH-SIMS minimizes validation MAE, then maximizes correlation.
The test split is not opened by the training command.

## Reference and composition

The additive native-feature RBF kernel has weights 0.6/0.2/0.2. UR-FUNNY uses
SVC C=10 and gamma=1. CH-SIMS uses SVR C=10, epsilon=0.1 and gamma=1.
MUStARD and MUStARD++ select gamma in {1,4} and C in {1,10} within each outer fold by mean
validation macro F1 of the final composition for neural seeds 42 and 93,
then validation accuracy, then lower C. Candidate order breaks any remaining
tie as in the archived selection code. Neither test labels nor other folds'
validation outcomes enter that choice. The architecture and lambda=0.25 stay fixed.

Bound binary neural logits with tanh(logit/2) and SVC margins with tanh(margin).
Clip regression scores to [-1,1]. The final score is 0.75*a + 0.25*n.

## Metrics

- MUStARD and MUStARD++: accuracy, weighted precision, weighted recall, weighted F1,
  macro F1, unweighted average recall, MAE and Pearson correlation.
  Decision rule: score >= 0. Pool five held-out folds once per seed.
- UR-FUNNY: MAE, Pearson correlation, accuracy and weighted F1.
  Decision rule: score >= 0. Additional diagnostic metrics are retained.
- CH-SIMS: clipped MAE/correlation, Acc-2, Acc-3, Acc-5 and weighted F1.
  Binary rule: target > 0 and score > 0. Acc-3 boundaries: -0.1,0.1;
  Acc-5 boundaries: -0.7,-0.1,0.1,0.7; digitize uses right=True.

All rates are fractions. Summaries use arithmetic means and sample SD (ddof=1)
over seeds 7,22,42,93,99. Reference/proposal-only diagnostics are not replacements
for complete PARE benchmark results.
