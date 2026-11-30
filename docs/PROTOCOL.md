# Leakage-Controlled Evaluation Protocol

This document specifies the evaluation protocol applied identically to all
seven models (DA-CBNet and the six tree baselines). It is the first
contribution of the paper and the reason the reported scores are
comparable across models.

## Data

- **Dataset:** Car-Hacking (HCRL / OCSLab, Korea University) —
  https://ocslab.hksecurity.net/Datasets/car-hacking-dataset
- **Subset:** the first 400,000 frames of each of the four attack captures
  (DoS, Fuzzy, gear spoofing, RPM spoofing) — 1,600,000 frames total.
- The attack-free log is **not** used; normal-class traffic is the ambient
  traffic inside the attack captures.
- Five classes: Normal, DoS, Fuzzy, Gear spoofing, RPM spoofing.

## Partitioning (Algorithm 1)

1. **Per-file chronological split.** Each capture is divided by frame index
   into 70% / 10% / 20% blocks for training / validation / test. No
   shuffling before splitting.
2. **Guard bands.** W = 32 frames are discarded at each partition boundary,
   so no window spans two partitions.
3. **Train-only fitting.** The timing standardiser (on log-transformed dt
   and dt-per-identifier) and the identifier vocabulary are fitted on the
   training pool only, then applied unchanged to validation and test.
   Identifiers seen only outside training map to the out-of-vocabulary
   index and never trigger a refit.
4. **Excluded features.** The raw timestamp index is excluded: it has the
   highest mutual information with the label but a minimal ANOVA F
   statistic — it would teach the model the order of the recordings, not
   the attack signature.

## Windowing

- Window = W = 32 consecutive frames (~7.8 ms of bus activity at the
  observed median inter-arrival time of 0.244 ms). Windows never cross
  capture boundaries.
- **Stride:** 1 for training (every temporal configuration is seen);
  W for validation and test, so no two evaluated windows share a frame.
- Windows containing any inter-arrival time > 1 s are discarded.
- Windows are stored as index pointers, not materialised tensors; memory
  is independent of stride.
- Training uses 120,000 windows uniformly sampled from ~1.12 million
  candidates; validation (4,996) and test (9,996) are used in full.
- **Window label:** the injected class if any attack frame is present in
  the window, else Normal.

## Test partition composition

| Class | Windows |
| --- | --- |
| Normal | 5,424 |
| DoS | 880 |
| Fuzzy | 917 |
| Gear spoofing | 1,310 |
| RPM spoofing | 1,465 |
| **Total** | **9,996** |

## Metrics

Accuracy, macro precision/recall/F1, weighted F1 on the held-out test
windows. Model selection by validation macro-F1 (not validation loss,
due to the extreme class imbalance). Multi-seed stability over seeds
42, 123, 2024, 3407, 7777.

## Scope

This protocol removes leakage; it does not restore the benchmark's
discriminative ability. Three of the four attack classes are byte-constant
injections, so the same signature legitimately appears on both sides of
the chronological split. Scores on this subset measure signature
recognition, not generalization — see the paper's redundancy analysis and
Discussion.
