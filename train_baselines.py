"""Train the six tree-based baselines on the 57-dimensional window summaries.

Same windows, partitions, and metrics as DA-CBNet (Section III-H / IV-C).
Paper macro-F1 reference: XGBoost 0.9997, LightGBM 0.9996, CatBoost 0.9996,
Random Forest 0.9995, Extra Trees 0.9992, Decision Tree 0.9990.

Usage:
    python train_baselines.py --data data/processed --configs models/configs
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier


def load(npz_path: Path):
    data = np.load(npz_path, allow_pickle=True)
    return data["summary57"], data["label"]


def build_model(name: str, params: dict, seed: int):
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)
    if name == "extra_trees":
        return ExtraTreesClassifier(random_state=seed, n_jobs=-1, **params)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=seed, n_jobs=-1, **params)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(random_state=seed, n_jobs=-1, verbose=-1, **params)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=seed, verbose=False, **params)
    raise ValueError(name)


BASELINES = ["xgboost", "lightgbm", "catboost",
             "random_forest", "extra_trees", "decision_tree"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--configs", type=Path, default=Path("models/configs"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("runs/baselines.json"))
    args = ap.parse_args()

    x_train, y_train = load(args.data / "train.npz")
    x_test, y_test = load(args.data / "test.npz")

    results = {}
    for name in BASELINES:
        cfg_path = args.configs / f"{name}.yaml"
        params = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else {}
        model = build_model(name, params or {}, args.seed)

        t0 = time.perf_counter()
        model.fit(x_train, y_train)
        train_s = time.perf_counter() - t0

        pred = model.predict(x_test)
        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
            "train_seconds": round(train_s, 1),
        }
        print(f"{name:14s} macro-F1 {results[name]['macro_f1']:.4f} "
              f"({train_s:.1f}s train)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
