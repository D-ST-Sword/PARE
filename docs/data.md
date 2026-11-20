# Prepared feature contract

Each neural split is `train.npz`, `valid.npz` or `test.npz`, with no pickled
objects. The fields are:

| Key | Type / shape | Meaning |
| --- | --- | --- |
| ids | Unicode `[N]` | Stable unique example IDs |
| target | float32 `[N]` | Signed binary labels or CH-SIMS sentiment |
| text | float32 `[N, Dt]` | Frozen pretrained text embedding |
| audio | float32 `[N, La, Da]` | Training-normalized acoustic features |
| vision | float32 `[N, Lv, Dv]` | Training-normalized visual features |
| audio_mask | bool `[N, La]` | Valid acoustic frames |
| vision_mask | bool `[N, Lv]` | Valid visual frames |

Binary targets are -1/+1. CH-SIMS preserves its continuous labels in [-1,1].
Padded positions must be zero and masked. Split IDs must be disjoint.
Text uses masked-mean last-hidden-state pooling including valid special tokens,
with maximum token length 64. English and Chinese encoders are not interchangeable.

For the neural path, fit channel-wise AV mean and SD on valid **training** frames;
floor SD at 1e-4, standardize, clip to [-10,10], and zero padding. Reuse those
statistics for validation and test. MUStARD and MUStARD++ fit these statistics separately
inside every outer fold. This CLI consumes the resulting arrays and does not
silently normalize them a second time.

Original MUStARD uses 690 targets and its released five speaker-dependent outer
folds (469/83/138 train/validation/test examples per fold). UR-FUNNY uses
7614/980/994 examples and CH-SIMS 1368/456/457. MUStARD++ uses the
registered 1202-target, five-fold utterance-stratified protocol; it is distinct
from the supplementary named-speaker-held-out experiment.

## Reference-path inputs

UR-FUNNY and CH-SIMS references use the same prepared arrays as the neural path:
text vectors plus valid-frame AV mean and SD. Each block is standardized with
training-only statistics and row-L2-normalized before kernel evaluation.

MUStARD and MUStARD++ references instead use **native, pre-normalization** text/audio/video
arrays. Store these in `foldX/native/{train,valid,test}.npz`, retaining identical
IDs and targets to the neural arrays. No masks are needed for these fixed native
sequences. The reference uses native AV temporal mean/SD and its own fitted
StandardScalers. This preserves the original experiment's separate input paths.

## Data providers

- MUStARD: https://github.com/soujanyaporia/MUStARD
- MUStARD++: https://github.com/cfiltnlp/MUStARD_Plus_Plus
- UR-FUNNY: https://github.com/ROC-HCI/UR-FUNNY
- CH-SIMS: https://github.com/thuiar/MMSA

The repository specifies the prepared-array interface. It does not redistribute
raw media, third-party feature caches, tokenizers, pretrained weights, or split
records derived from licensed data. Exact historical replay requires the same
prepared features and split-ID manifests used in the experiments.
