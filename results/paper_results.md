# Results — as reported in the paper

These are the published numbers (AIEI 2027, Paper ID 1240), reproduced here
for reference. Files produced by running this repository (`runs/*/result.json`,
`runs/*/evaluation.json`, `runs/baselines.json`) are the reimplementation's
outputs and may differ slightly; treat the tables below as the authoritative
record of the paper's experiments.

## Test performance (9,996 held-out windows)

| Model | Accuracy | Precision (macro) | Recall (macro) | Macro-F1 | Weighted F1 | Training time (s) |
| --- | --- | --- | --- | --- | --- | --- |
| DA-CBNet (seed 42) | 0.9998 | 0.9998 | 0.9998 | 0.9998 | 0.9998 | 254.6 |
| XGBoost | 0.9997 | 0.9998 | 0.9997 | 0.9997 | 0.9997 | 27.8 |
| LightGBM | 0.9997 | 0.9997 | 0.9996 | 0.9996 | 0.9997 | 35.0 |
| CatBoost | 0.9996 | 0.9996 | 0.9995 | 0.9996 | 0.9996 | 216.0 |
| Random Forest | 0.9995 | 0.9996 | 0.9993 | 0.9995 | 0.9995 | 79.6 |
| Extra Trees | 0.9993 | 0.9994 | 0.9989 | 0.9992 | 0.9993 | 17.7 |
| Decision Tree | 0.9991 | 0.9988 | 0.9993 | 0.9990 | 0.9991 | 10.5 |

DA-CBNet misclassifies 2 of 9,996 windows vs. 9 for the decision tree
(margin: 7 windows). The full two-window error budget is bidirectional
confusion between gear spoofing and normal traffic.

## Multi-seed stability (5 seeds)

| Seed | Best val macro-F1 | Test accuracy | Test precision (macro) | Test recall (macro) | Test macro-F1 |
| --- | --- | --- | --- | --- | --- |
| 42 | 1.0000 | 0.9999 | 1.0000 | 0.9998 | 0.9999 |
| 123 | 1.0000 | 0.9999 | 0.9998 | 1.0000 | 0.9999 |
| 2024 | 1.0000 | 0.9997 | 0.9996 | 0.9997 | 0.9996 |
| 3407 | 1.0000 | 0.9999 | 0.9998 | 1.0000 | 0.9999 |
| 7777 | 1.0000 | 0.9998 | 0.9998 | 0.9998 | 0.9998 |
| Mean ± SD | 1.0000 ± 0.0000 | 0.99984 ± 0.00009 | 0.99980 ± 0.00015 | 0.99986 ± 0.00013 | 0.99982 ± 0.00013 |

The SD of 0.00013 is equivalent to about one test window.

## Deployment profile (workstation CUDA device)

| Metric | Value |
| --- | --- |
| Trainable parameters | 773,470 |
| Single-precision model size | 3.09 MB |
| Single-window latency (batch 1) | 2.486 ms |
| Latency (batch 32) | 3.467 ms |
| Latency (batch 256) | 9.681 ms (0.038 ms amortised per window) |
| Single-window throughput | 12,871 frames/s |
| Headroom over 500 kbps bus load (~3,000 fps) | 4.3× |
| Batched throughput ceiling | 846,173 frames/s |
| Detection latency per window | ≈ 7.8 ms window span + 2.5 ms inference |

Workstation figures indicate computational feasibility only — not
suitability for resource-constrained automotive ECUs; embedded validation
is future work.

## Key finding: benchmark saturation

Under exact-match de-duplication, DoS, gear-spoofing, and RPM-spoofing
injections each reduce to a single unique frame (byte-constant); fuzzy
injection is separable by identifier count alone (2,048 identifiers vs.
26 legitimate). Near-perfect scores on this subset reflect signature
recognition, not generalization to unseen vehicles or attack types.
