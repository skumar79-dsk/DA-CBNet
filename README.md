# DA-CBNet

**Dual-Stream Attention-Based CAN Bus Intrusion Detection with Leakage-Controlled Evaluation and Benchmark Saturation Analysis**

Senthilkumar Durairajan — accepted at AIEI 2027, Track 4: AI for Industry 5.0, Robotics and Automation (Paper ID 1240).

This repository contains the complete training pipeline, preprocessing scripts, model configurations, and seed list for the paper.

## Overview

DA-CBNet is a dual-stream deep network for five-class intrusion detection on Controller Area Network (CAN) bus traffic. One stream processes identifier and sequence information; the other processes payload and timing information. Both streams use multi-scale convolutions and squeeze-and-excitation attention; multi-head self-attention is applied along the temporal axis of the fused representation.

The paper's central finding is **benchmark saturation**: under a fully leakage-controlled protocol, DA-CBNet reaches a macro-F1 of 0.9998 on 9,996 held-out windows — but six classical tree baselines reach 0.9990–0.9997 on the same windows, and a redundancy analysis shows that three of the four attack classes are byte-constant injections. Near-perfect scores on this benchmark subset measure signature recognition, not generalization to unseen vehicles, attack types, or real-world CAN environments.

## Repository layout

```
preprocessing/      # Parsing, cleaning, per-file chronological split, guard bands,
                    # windowing (W = 32), 57-feature window summaries for tree baselines
models/
  da_cbnet.py       # Dual-stream architecture (773,470 parameters)
  configs/          # Configurations for all seven models
    da_cbnet.yaml
    xgboost.yaml
    lightgbm.yaml
    catboost.yaml
    random_forest.yaml
    extra_trees.yaml
    decision_tree.yaml
train.py            # DA-CBNet training (PyTorch)
train_baselines.py  # Six tree-based baselines on the 57-dim window summaries
evaluate.py         # Test-set evaluation, confusion matrices, latency profiling
requirements.txt
```

## Dataset

The experiments use the **Car-Hacking dataset** (HCRL / OCSLab, Korea University):
https://ocslab.hksecurity.net/Datasets/car-hacking-dataset

The dataset is **not redistributed** in this repository. Download it from the link above and place the capture files under `data/raw/`.

**Subset rule:** only the **first 400,000 frames of each capture** are used (1,600,000 frames total across the four attack captures). The attack-free log is not used; normal traffic is taken from the attack captures.

## Evaluation protocol (leakage-controlled)

- **Per-file chronological split**: 70% / 10% / 20% of each capture by frame index into train / validation / test.
- **Guard bands**: W frames discarded at each partition boundary, so no window spans two partitions.
- **Windowing**: nominal window size W = 32 frames (~7.8 ms of bus activity). Stride 1 for training (120,000 uniformly sampled windows); stride W for validation (4,996 windows) and test (9,996 windows), so no two evaluated windows share a frame.
- **Train-only fitting**: all scalers and vocabularies are fitted on the training partition only; the raw timestamp index is excluded as a feature.
- The identical protocol is applied to all seven models.

## Training configuration (DA-CBNet)

| Setting | Value |
| --- | --- |
| Framework | PyTorch |
| Optimizer | Adam, initial learning rate 1e-3, annealing schedule |
| Batch size | 256 windows |
| Max epochs | 25, early stopping on validation macro-F1 |
| Loss | Class-balanced focal loss (gamma = 2.0, beta = 0.999) |
| Seeds | 42 (reference run), 123, 2024, 3407, 7777 |

Python, NumPy, and PyTorch random seeds are all set per run.

## Reproduction

```bash
pip install -r requirements.txt

# 1. Preprocess: split, guard bands, windowing, feature extraction
python preprocessing/prepare.py --data data/raw --out data/processed

# 2. Train DA-CBNet (reference run)
python train.py --config models/configs/da_cbnet.yaml --seed 42

# 3. Multi-seed stability
for s in 42 123 2024 3407 7777; do python train.py --config models/configs/da_cbnet.yaml --seed $s; done

# 4. Tree baselines on the 57-dim window summaries
python train_baselines.py --configs models/configs/

# 5. Evaluation and latency profile
python evaluate.py --checkpoint runs/seed42/best.pt
```

## Results summary

| Model | Macro-F1 (9,996 test windows) |
| --- | --- |
| DA-CBNet | 0.9998 (0.99982 ± 0.00013 over 5 seeds) |
| XGBoost | 0.9997 |
| LightGBM | 0.9996 |
| CatBoost | 0.9996 |
| Random Forest | 0.9995 |
| Extra Trees | 0.9992 |
| Decision Tree | 0.9990 |

DA-CBNet: 773,470 parameters, 3.09 MB (single precision), 2.486 ms per window at batch size 1 on a workstation-class CUDA device. Latency figures indicate computational feasibility only and are not evidence of suitability for resource-constrained automotive ECUs.

## Scope

Results apply to this benchmark subset and window-based formulation only: a single vehicle, four staged injection attacks, and the first 400,000 frames of each capture. See the paper's Discussion for the full benchmark-saturation analysis and its limitations.

## Citation

```bibtex
@inproceedings{durairajan2027dacbnet,
  author    = {Durairajan, Senthilkumar},
  title     = {{DA-CBNet}: Dual-Stream Attention-Based {CAN} Bus Intrusion Detection
               with Leakage-Controlled Evaluation and Benchmark Saturation Analysis},
  booktitle = {Proc. AIEI 2027},
  year      = {2027}
}
```

(Update the BibTeX entry with page numbers and DOI once the proceedings are published.)

## Contact

Senthilkumar Durairajan — gladisen@gmail.com
