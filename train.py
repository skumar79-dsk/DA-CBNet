"""Train DA-CBNet under the leakage-controlled protocol (Section III-J).

Configuration (Table VII): Adam, initial LR 1e-3 with cosine annealing,
batch size 256 windows, max 25 epochs, early stopping on validation
macro-F1, class-balanced focal loss (gamma = 2.0, beta = 0.999).
Seeds: 42 (reference run), 123, 2024, 3407, 7777.

Usage:
    python train.py --config models/configs/da_cbnet.yaml --seed 42
    for s in 42 123 2024 3407 7777; do python train.py --seed $s; done
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset

from models.da_cbnet import DACBNet, ID_BITS


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class WindowDataset(Dataset):
    """Windows stored as index pointers into the per-partition frame array
    (memory independent of stride, as in the paper); tensors are gathered
    on the fly."""

    def __init__(self, npz_path: Path, window: int):
        data = np.load(npz_path, allow_pickle=True)
        cols = {c: j for j, c in enumerate(data["frame_cols"])}
        self.frame = data["frame"]
        self.start = data["start"]
        self.label = data["label"]
        self.window = window
        self.c = cols
        self.payload_idx = [cols[f"d{i}"] for i in range(8)]
        # Stream B = 8 payload bytes + DLC + 5 engineered descriptors
        self.descr_idx = [cols["dt_z"], cols["dt_id_z"], cols["hamming"],
                          cols["run_freq"], cols["repeated"]]

    def __len__(self) -> int:
        return len(self.start)

    def __getitem__(self, i: int):
        w = self.frame[self.start[i]: self.start[i] + self.window]
        can_id = w[:, self.c["can_id_int"]].astype(np.int64)
        # 29-bit identifier vector (extended format), eq. in Section III-F
        bits = ((can_id[:, None] >> np.arange(ID_BITS)[None, :]) & 1).astype(np.float32)
        id_idx = w[:, self.c["id_idx"]].astype(np.int64)
        payload = w[:, self.payload_idx].astype(np.float32) / 255.0
        dlc = w[:, self.c["dlc"], None].astype(np.float32) / 8.0
        descr = w[:, self.descr_idx].astype(np.float32)
        x_b = np.concatenate([payload, dlc, descr], axis=1)  # (W, 14)
        dt = w[:, self.c["dt"]].astype(np.float32)
        return (torch.from_numpy(bits), torch.from_numpy(id_idx),
                torch.from_numpy(x_b), torch.from_numpy(dt),
                int(self.label[i]))


def class_balanced_focal_loss(
    logits: torch.Tensor, target: torch.Tensor, class_counts: torch.Tensor,
    beta: float = 0.999, gamma: float = 2.0,
) -> torch.Tensor:
    """Class-balanced focal loss, eqs. (19)-(21): weights from the effective
    number of samples E_k = (1 - beta^n_k) / (1 - beta)."""
    effective = (1.0 - torch.pow(beta, class_counts.clamp(min=1))) / (1.0 - beta)
    alpha = 1.0 / effective
    alpha = alpha / alpha.sum() * len(class_counts)
    log_p = F.log_softmax(logits, dim=1)
    p_t = log_p.gather(1, target.unsqueeze(1)).squeeze(1).exp()
    ce = F.nll_loss(log_p, target, weight=alpha.to(logits.device), reduction="none")
    return (((1.0 - p_t) ** gamma) * ce).mean()


@torch.no_grad()
def evaluate_macro_f1(model: torch.nn.Module, loader: DataLoader, device) -> float:
    model.eval()
    preds, ys = [], []
    for bits, idx, xb, dt, y in loader:
        logits = model(bits.to(device), idx.to(device), xb.to(device), dt.to(device))
        preds.append(logits.argmax(1).cpu())
        ys.append(y)
    if not preds:
        return 0.0
    return f1_score(torch.cat(ys).numpy(), torch.cat(preds).numpy(),
                    average="macro", zero_division=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("models/configs/da_cbnet.yaml"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", type=Path, default=Path("runs"))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads((args.data / "meta.json").read_text())

    train_ds = WindowDataset(args.data / "train.npz", meta["window"])
    val_ds = WindowDataset(args.data / "val.npz", meta["window"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"])

    model = DACBNet(id_vocab_size=meta["vocab_size"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["max_epochs"])
    counts = torch.bincount(torch.as_tensor(train_ds.label), minlength=5).float()

    run_dir = args.outdir / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_f1, patience = -1.0, 0

    for epoch in range(cfg["max_epochs"]):
        model.train()
        for bits, idx, xb, dt, y in train_loader:
            loss = class_balanced_focal_loss(
                model(bits.to(device), idx.to(device), xb.to(device), dt.to(device)),
                y.to(device), counts.to(device),
                beta=cfg["cb_beta"], gamma=cfg["focal_gamma"])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        val_f1 = evaluate_macro_f1(model, val_loader, device)
        improved = val_f1 > best_f1
        if improved:
            best_f1, patience = val_f1, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            patience += 1
        print(f"epoch {epoch + 1}: val macro-F1 {val_f1:.4f} (best {best_f1:.4f})")
        if patience >= cfg.get("early_stop_patience", 5):
            print("early stopping on validation macro-F1")
            break

    (run_dir / "result.json").write_text(json.dumps(
        {"seed": args.seed, "best_val_macro_f1": best_f1}, indent=2))
    print(f"Best validation macro-F1: {best_f1:.4f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
