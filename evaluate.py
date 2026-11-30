"""Evaluate a trained DA-CBNet checkpoint: test metrics, confusion matrix,
and the deployment latency profile (Section IV-I / Table XIV).

Latency protocol: 10 warm-up iterations with explicit device
synchronisation, then timed inference at batch sizes 1, 32 and 256.
Paper reference (workstation CUDA device): 2.486 ms at batch 1,
3.467 ms at batch 32, 9.681 ms at batch 256 (0.038 ms amortised).
Note: workstation figures indicate computational feasibility only, not
suitability for resource-constrained automotive ECUs.

Usage:
    python evaluate.py --checkpoint runs/seed42/best.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader

from models.da_cbnet import DACBNet, count_parameters
from train import WindowDataset

WARMUP_ITERS = 10
LATENCY_BATCHES = (1, 32, 256)


@torch.no_grad()
def latency_profile(model, ds, device) -> dict:
    model.eval()
    out = {}
    for bs in LATENCY_BATCHES:
        loader = DataLoader(ds, batch_size=bs)
        batch = next(iter(loader))
        bits, idx, xb, dt, _ = [b.to(device) if torch.is_tensor(b) else b for b in batch]
        for _ in range(WARMUP_ITERS):
            model(bits, idx, xb, dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            model(bits, idx, xb, dt)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / iters * 1000.0
        out[f"batch_{bs}_ms"] = round(ms, 3)
        out[f"batch_{bs}_amortised_ms_per_window"] = round(ms / bs, 4)
    return out


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("runs/seed42/best.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((args.data / "meta.json").read_text())

    model = DACBNet(id_vocab_size=meta["vocab_size"]).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    test_ds = WindowDataset(args.data / "test.npz", meta["window"])
    loader = DataLoader(test_ds, batch_size=256)

    preds, ys = [], []
    for bits, idx, xb, dt, y in loader:
        logits = model(bits.to(device), idx.to(device), xb.to(device), dt.to(device))
        preds.append(logits.argmax(1).cpu())
        ys.append(y)
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(ys).numpy()

    n_params = count_parameters(model)
    report = {
        "test_windows": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "trainable_parameters": n_params,
        "model_size_mb_fp32": round(n_params * 4 / 1e6, 2),
        "latency": latency_profile(model, test_ds, device),
        "device": str(device),
    }
    print(json.dumps(report, indent=2))
    out = args.out or args.checkpoint.parent / "evaluation.json"
    Path(out).write_text(json.dumps(report, indent=2))
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
