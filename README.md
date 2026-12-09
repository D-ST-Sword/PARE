<div align="center">

# PARE

**PARE: Proximal Decision Revision for Multimodal Sarcasm Detection**

Jiahao Qin · Yiwen Wang

[Manuscript v31](paper/v31/) · [Datasets](#datasets) · [Installation](#installation) · [Data](#data) · [Training and evaluation](#training-and-evaluation) · [Protocol](docs/protocol.md)

</div>

PARE (Proximal Anchoring of Relational Evidence) separates the formation of a corrective direction from the regulation of its influence. A native-feature reference preserves an existing judgment; a relational-temporal proposal reads pairwise modality relations and changes in audiovisual delivery. Their difference supplies a revision, and a reference-centered proximal operator controls how far that revision moves the final prediction.

## Datasets

| Dataset | Task | Use in PARE | Official source and download instructions |
| --- | --- | --- | --- |
| MUStARD | Multimodal sarcasm detection | Main benchmark | [Dataset repository](https://github.com/soujanyaporia/MUStARD) |
| MUStARD++ | Multimodal sarcasm detection | Main benchmark | [Dataset repository](https://github.com/cfiltnlp/MUStARD_Plus_Plus) |
| CH-SIMS (ACL 2020) | Chinese multimodal sentiment analysis | Sentiment extension | [MMSA dataset downloads](https://github.com/thuiar/MMSA#2-datasets) |
| UR-FUNNY | Multimodal humor detection | Supplementary experiment | [Dataset repository](https://github.com/ROC-HCI/UR-FUNNY) |

Obtain the data from the original providers above. See [Data](#data) and [input files and preprocessing](docs/data.md) for the feature arrays used by PARE.

## Model overview

![PARE model and reference-relative revision](docs/figures/Fig1_PARE_v31.png)

The two predictors are trained separately on the task labels. At inference, PARE computes `d = n - a` and `s = a + d / 4`. The same rule contracts proposal displacement and restricts possible class reversals to reference scores in `[-1/3, 1/3]`. [Method and figure guide](docs/method.md) connects the implementation to the correction-utility condition and the exact decision envelope.

[Editable Figure 1](docs/figures/Fig1_PARE_v31.drawio) and [vector artwork](docs/figures/Fig1_PARE_v31.svg) accompany the preview.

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
| [MUStARD](https://github.com/soujanyaporia/MUStARD) (`mustard`) | RoBERTa-large | 1024 / 25 / 2048 |
| [MUStARD++](https://github.com/cfiltnlp/MUStARD_Plus_Plus) (`mustardpp`) | RoBERTa-large | 1024 / 25 / 2048 |
| [CH-SIMS](https://github.com/thuiar/MMSA) (`sims`) | Chinese RoBERTa-wwm-ext | 768 / 33 / 709 |
| [UR-FUNNY](https://github.com/ROC-HCI/UR-FUNNY) (`urfunny`, supplement) | RoBERTa-large | 1024 / 81 / 371 |

## Training and evaluation

For each sarcasm outer fold, train neural proposals first. Fit the reference with the native feature arrays and validation predictions from seeds 42 and 93, then evaluate each seed's paired reference and proposal. Each command writes to a new output directory.

```bash
python -m pare.cli neural --dataset mustard --seed 42 \
  --data data/mustard/fold0 --device cuda:0 --output runs/mustard_f0_s42

python -m pare.cli neural --dataset mustard --seed 93 \
  --data data/mustard/fold0 --device cuda:0 --output runs/mustard_f0_s93

python -m pare.cli anchor --dataset mustard \
  --data data/mustard/fold0/native \
  --proposal-valid runs/mustard_f0_s42/valid.npz runs/mustard_f0_s93/valid.npz \
  --output runs/mustard_f0_reference

python -m pare.cli evaluate --dataset mustard \
  --data data/mustard/fold0/test.npz \
  --native-data data/mustard/fold0/native/test.npz \
  --checkpoint runs/mustard_f0_s42/best.pt \
  --anchor runs/mustard_f0_reference/anchor.joblib \
  --device cuda:0 --output runs/mustard_f0_s42_test
```

The paper uses 30 epochs and seeds **7, 22, 42, 93 and 99**. Evaluation writes the reference, proposal and composed scores together with the task metrics. Reported rates in the output files are fractions.

Repeat for all five outer folds and all five seeds. Pool held-out predictions once per seed before computing F1. For **MUStARD++**, use `--dataset mustardpp` with its own fold manifests and feature arrays; do not mix the two corpora's partitions. The [protocol](docs/protocol.md) describes the original and expanded folds.

For **CH-SIMS**, use `--dataset sims` and the Chinese feature cache. Its reference uses the prepared arrays and fixed hyperparameters:

```bash
python -m pare.cli anchor --dataset sims \
  --data data/sims --output runs/sims_reference
```

Train and evaluate neural proposals with the same commands using the appropriate dataset key, paths and seed; `--native-data` is required only for the sarcasm protocols. The supplementary UR-FUNNY experiment uses `--dataset urfunny` and its fixed train/validation/test split.

## Implementation

| Component | Source |
| --- | --- |
| Additive kernel reference | [kernel_core.py](pare/kernel_core.py) |
| Neural proposal, pairwise projection, audiovisual dynamics | [model.py](pare/model.py), [relation.py](pare/relation.py), [spiking.py](pare/spiking.py) |
| Training and inference | [cli.py](pare/cli.py) |
| Task metrics and checks | [metrics.py](pare/metrics.py), [verification notes](docs/verification.md) |

This repository contains the implementation. For benchmark access and feature preparation, consult the dataset links above and the input specification.
