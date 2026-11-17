<div align="center">

<h1>PARE</h1>
<h3>Proximal Anchoring of Relational Evidence<br>for Multimodal Affective Understanding</h3>
<p><strong>Jiahao Qin and Yiwen Wang</strong></p>
<p>PyTorch · scikit-learn · SpikingJelly</p>
<p><a href="#overview">Overview</a> | <a href="#installation">Installation</a> | <a href="#data">Data</a> | <a href="#training">Training</a> | <a href="#evaluation">Evaluation</a></p>
</div>

---

**Author implementation of PARE.** PARE separates native-feature discrimination,
learned relational evidence, and their influence on the final prediction.
A multimodal kernel reference and a separately supervised neural proposal are
combined through a reference-centered proximal map.

**Private research repository.** The manuscript is being prepared for submission.
This repository is not a public data or checkpoint release.

## Overview

**The central question:** which learned predictions provide useful corrections
to an established reference, rather than merely performing well in isolation?

1. **Native-feature reference.** An additive RBF kernel preserves modality-specific
   similarities and fits a support-vector classifier or regressor.
2. **Relational-temporal proposal.** Private states, compact orthonormal relation
   coordinates, and residual audiovisual PLIF dynamics produce a neural estimate.
3. **Proximal anchoring.** A fixed reference-centered regularizer controls the
   proposed revision: `s = (3*a + n)/4`, with both scores bounded to `[-1,1]`.

Both paths use complete text, audio, and visual inputs. They are independently
supervised on the task labels; the proposal does not distill the reference.

| Component | Source |
| --- | --- |
| Fixed neural proposal | [`pare/model.py`](pare/model.py), [`pare/architecture.py`](pare/architecture.py) |
| Private encoders and relational coordinates | [`pare/layers.py`](pare/layers.py), [`pare/relation.py`](pare/relation.py) |
| Residual parametric LIF dynamics | [`pare/spiking.py`](pare/spiking.py) |
| Kernel reference | [`pare/kernel_core.py`](pare/kernel_core.py) |
| Training, anchor fitting, evaluation | [`pare/cli.py`](pare/cli.py) |
| Dataset-specific metrics | [`pare/metrics.py`](pare/metrics.py) |
| Input specification and reproduction protocol | [`docs/data.md`](docs/data.md), [`docs/protocol.md`](docs/protocol.md) |

This code-only release excludes datasets, pretrained weights, trained checkpoints,
per-sample results, baseline implementations, manuscript sources, and server tools.

## Installation

Install a PyTorch build suitable for your hardware, then:

```bash
git clone https://github.com/D-ST-Sword/PARE.git
cd PARE
python -m pip install -e .
python -m unittest discover -s tests -v
python -m pare.cli --help
```

Repository access requires authorization while it remains private. Tests use
synthetic arrays; no pretrained model or benchmark download is required.
The SpikingJelly adapter uses its PyTorch backend, not custom CUDA kernels.

## Data

| Dataset | CLI name | Frozen text encoder | Text / audio / visual widths |
| --- | --- | --- | --- |
| MUStARD++ | `mustardpp` | RoBERTa-large | 1024 / 25 / 2048 |
| UR-FUNNY | `urfunny` | RoBERTa-large | 1024 / 81 / 371 |
| CH-SIMS | `sims` | Chinese RoBERTa-wwm-ext | 768 / 33 / 709 |

Obtain features and pretrained encoders under the original providers' terms.
The executable interface starts from prepared feature arrays, not raw video.
See [data.md](docs/data.md) for normalization, masks, IDs and labels.
The reference and neural paths have distinct MUStARD++ preprocessing contracts.

## Training

The paper uses seeds **7, 22, 42, 93 and 99**, 30 epochs and validation checkpoint
selection. An example for UR-FUNNY:

```bash
python -m pare.cli neural --dataset urfunny --seed 42 \
  --data data/urfunny --device cuda:0 --output runs/urfunny_s42

python -m pare.cli anchor --dataset urfunny \
  --data data/urfunny --output runs/urfunny_reference
```

The deterministic reference is fitted once for UR-FUNNY or CH-SIMS and reused
across neural seeds. `--epochs` is exposed for smoke tests; the paper uses 30.
Each command requires a new output directory and saves one selected model.

### MUStARD++ folds

Use the registered five outer folds and fixed parallel/BCE neural configuration.
For each fold, train the five neural seeds. Select reference `gamma` and `C`
using **that fold's validation data only**, with neural seeds 42 and 93:

```bash
python -m pare.cli anchor --dataset mustardpp \
  --data data/mustardpp/fold0/native \
  --proposal-valid runs/fold0_s42/valid.npz runs/fold0_s93/valid.npz \
  --output runs/fold0_reference
```

Keep the additive weights `(0.6, 0.2, 0.2)` and proximal coefficient fixed.
Pool the five held-out prediction vectors once per seed; do not average fold F1s.
See [protocol.md](docs/protocol.md) for the validation rule and complete metrics.

## Evaluation

```bash
python -m pare.cli evaluate --dataset urfunny \
  --data data/urfunny/test.npz --checkpoint runs/urfunny_s42/best.pt \
  --anchor runs/urfunny_reference/anchor.joblib \
  --device cuda:0 --output runs/urfunny_s42_test
```

MUStARD++ additionally requires `--native-data data/mustardpp/fold0/native/test.npz`.
Evaluation writes aligned reference, bounded proposal and final predictions,
plus all dataset-specific metrics. Rates are fractions, not percentages.
Load only trusted PyTorch and joblib checkpoints.

## Inference API

```python
import torch
from pare import Proposal, bound_proposal, compose

model = Proposal("urfunny").eval()
state = torch.load("runs/urfunny_s42/best.pt", map_location="cpu", weights_only=False)
model.load_state_dict(state["state_dict"], strict=True)
with torch.no_grad():
    raw_neural = model(batch)["prediction"].numpy()
n = bound_proposal("urfunny", raw_neural)
prediction = compose(reference_scores, n)
```

`batch` contains pooled text, temporal audio/visual features and boolean masks.
The API does not invoke a text encoder; its output must already be cached.

## Reproducibility

Seventeen computation objects are retained unchanged from the experiment code,
with source-object hashes in [`docs/source_objects.json`](docs/source_objects.json).
Imports, paths and command-line packaging are portable. Tests cover repeatable
forward passes, gradients, checkpoint loading, kernel behavior, exact proximal
identities, and metric boundaries. Verification details are in
[`docs/verification.md`](docs/verification.md).

## Manuscript

Jiahao Qin and Yiwen Wang. **PARE: Proximal Anchoring of Relational Evidence for
Multimodal Affective Understanding.** Manuscript in preparation, 2026.

No publication DOI or arXiv identifier is assigned in this repository.

## Rights and Dependencies

Copyright (c) 2026 Jiahao Qin and Yiwen Wang. All rights reserved pending a
separate release-license decision. Third-party libraries, datasets and pretrained
models retain their own licenses and access terms. SpikingJelly is installed as
a dependency; its library source is not bundled here.
