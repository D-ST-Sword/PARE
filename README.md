<div align="center">

# PARE

**Proximal Anchoring of Relational Evidence for Multimodal Affective Understanding**

Jiahao Qin · Yiwen Wang

[Installation](#installation) · [Data](#data) · [Training and evaluation](#training-and-evaluation) · [Protocol](docs/protocol.md)

</div>

PARE starts with a kernel prediction from text, audio and video. A second model reads the same utterance through pairwise modality projections and a temporal audiovisual pathway. At inference, the prediction moves one quarter of the way from the kernel score `a` toward the bounded neural score `n`: `a + (n - a) / 4`. The two predictors are trained separately on the task labels.

## Installation

Install PyTorch for your hardware, then run:

```bash
git clone https://github.com/D-ST-Sword/PARE.git
cd PARE
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Data

The commands take prepared feature arrays with aligned utterance IDs. Obtain the datasets from the original providers; see [input files and preprocessing](docs/data.md) for array keys, masks and normalization.

| Dataset (CLI key) | Text encoder | Text / audio / visual dimensions |
| --- | --- | --- |
| [MUStARD++](https://github.com/cfiltnlp/MUStARD_Plus_Plus) (`mustardpp`) | RoBERTa-large | 1024 / 25 / 2048 |
| [UR-FUNNY](https://github.com/ROC-HCI/UR-FUNNY) (`urfunny`) | RoBERTa-large | 1024 / 81 / 371 |
| [CH-SIMS](https://github.com/thuiar/MMSA) (`sims`) | Chinese RoBERTa-wwm-ext | 768 / 33 / 709 |

## Training and evaluation

For UR-FUNNY, fit the reference once, then train a neural proposal for each seed. Each command writes to a new output directory.

```bash
python -m pare.cli anchor --dataset urfunny \
  --data data/urfunny --output runs/urfunny_reference

python -m pare.cli neural --dataset urfunny --seed 42 \
  --data data/urfunny --device cuda:0 --output runs/urfunny_s42

python -m pare.cli evaluate --dataset urfunny \
  --data data/urfunny/test.npz --checkpoint runs/urfunny_s42/best.pt \
  --anchor runs/urfunny_reference/anchor.joblib \
  --device cuda:0 --output runs/urfunny_s42_test
```

The paper uses 30 epochs and seeds **7, 22, 42, 93 and 99**. Evaluation writes the reference, proposal and composed scores together with the task metrics. Reported rates in the output files are fractions.

For **CH-SIMS**, use `--dataset sims` and the Chinese feature cache. For **MUStARD++**, train the neural models on each outer fold first. Fit that fold's reference with its native feature arrays and the validation predictions from seeds 42 and 93:

```bash
python -m pare.cli anchor --dataset mustardpp \
  --data data/mustardpp/fold0/native \
  --proposal-valid runs/fold0_s42/valid.npz runs/fold0_s93/valid.npz \
  --output runs/fold0_reference
```

Pass `--native-data data/mustardpp/fold0/native/test.npz` at evaluation. Pool the five held-out folds once per seed before computing F1. The [protocol](docs/protocol.md) describes fold selection and scoring.

## Implementation

| Component | Source |
| --- | --- |
| Additive kernel reference | [kernel_core.py](pare/kernel_core.py) |
| Neural proposal, pairwise projection, audiovisual dynamics | [model.py](pare/model.py), [relation.py](pare/relation.py), [spiking.py](pare/spiking.py) |
| Training and inference | [cli.py](pare/cli.py) |
| Task metrics and checks | [metrics.py](pare/metrics.py), [verification notes](docs/verification.md) |

This repository contains the implementation. For benchmark access and feature preparation, consult the dataset links above and the input specification.
