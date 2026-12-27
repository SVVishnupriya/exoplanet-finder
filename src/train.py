"""Training pipeline for ExoplanetDualCNN supporting cached and synthetic_bootstrap modes."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import ExoplanetDualCNN
from src.phase_folding import (
    GLOBAL_BINS,
    LOCAL_BINS,
    bin_phase_view,
    compute_local_half_window,
    normalize_kepid,
)


def _assemble_cached_arrays(
    dataset_npz: str = "data/dataset.npz",
    cache_dir: str = "data/star_cache",
    splits_csv: str = "data/splits.csv",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load data/dataset.npz if present, or assemble from data/star_cache/ + data/splits.csv."""
    ds_path = Path(dataset_npz)
    if ds_path.exists():
        d = np.load(ds_path)
        return (
            np.asarray(d["global_view"], dtype=np.float32),
            np.asarray(d["local_view"], dtype=np.float32),
            np.asarray(d["labels"], dtype=np.int64),
            np.asarray(d["splits"], dtype=str),
        )

    splits_path = Path(splits_csv)
    cache_path = Path(cache_dir)
    if not splits_path.exists() or not cache_path.exists():
        return (
            np.empty((0, GLOBAL_BINS), dtype=np.float32),
            np.empty((0, LOCAL_BINS), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=str),
        )

    df = pd.read_csv(splits_path)
    g_list: List[np.ndarray] = []
    l_list: List[np.ndarray] = []
    y_list: List[int] = []
    s_list: List[str] = []

    for _, row in df.iterrows():
        kepid = normalize_kepid(row.get("kepid"))
        if kepid is None:
            continue
        star_file = cache_path / f"kic_{kepid}.npz"
        if not star_file.exists():
            continue
        cached = np.load(star_file)
        g_list.append(np.asarray(cached["global_view"], dtype=np.float32))
        l_list.append(np.asarray(cached["local_view"], dtype=np.float32))
        y_list.append(int(row["label"]))
        s_list.append(str(row.get("split", "train")))

    if not g_list:
        return (
            np.empty((0, GLOBAL_BINS), dtype=np.float32),
            np.empty((0, LOCAL_BINS), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=str),
        )

    return (
        np.asarray(g_list, dtype=np.float32),
        np.asarray(l_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.int64),
        np.asarray(s_list, dtype=str),
    )


def _synthesize_sample(
    label: int,
    period: float,
    duration_hours: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a realistic synthetic planet transit (1) or false positive EB/noise (0) view pair."""
    phase = np.linspace(-0.5, 0.5, 2500)
    half_win = compute_local_half_window(period, duration_hours)
    dur_phase = np.clip((duration_hours / 24.0) / max(period, 0.2), 0.006, 0.12)
    half_dur = dur_phase / 2.0
    noise_level = float(rng.uniform(0.0008, 0.0032))

    if label == 1:
        # U-shaped planetary transit (flat-bottomed with gentle limb-darkened ingress/egress)
        depth = float(rng.uniform(0.004, 0.025))
        u = np.abs(phase) / max(half_dur, 1e-4)
        dip = np.where(u <= 1.0, -depth * (1.0 - np.power(u, rng.uniform(3.0, 5.0))), 0.0)
        flux = 1.0 + dip + rng.normal(0.0, noise_level, size=len(phase))
    else:
        fp_type = rng.choice(["v_eb", "secondary_eb", "sinusoid_noise"])
        if fp_type == "v_eb":
            # Deep V-shaped grazing eclipsing binary
            depth = float(rng.uniform(0.025, 0.08))
            u = np.abs(phase) / max(half_dur * 1.15, 1e-4)
            dip = np.where(u <= 1.0, -depth * (1.0 - u), 0.0)
            flux = 1.0 + dip + rng.normal(0.0, noise_level * 1.2, size=len(phase))
        elif fp_type == "secondary_eb":
            # Primary dip + secondary eclipse near phase +/-0.5 (or eccentric offset)
            depth = float(rng.uniform(0.015, 0.055))
            sec_depth = depth * float(rng.uniform(0.25, 0.75))
            sec_center = float(rng.choice([-0.48, 0.48, rng.uniform(0.32, 0.48)]))
            u1 = np.abs(phase) / max(half_dur, 1e-4)
            u2 = np.abs(phase - sec_center) / max(half_dur * 0.9, 1e-4)
            dip1 = np.where(u1 <= 1.0, -depth * (1.0 - u1), 0.0)
            dip2 = np.where(u2 <= 1.0, -sec_depth * (1.0 - u2), 0.0)
            flux = 1.0 + dip1 + dip2 + rng.normal(0.0, noise_level, size=len(phase))
        else:
            # Stellar spot / sinusoidal variability without clean transit
            amp = float(rng.uniform(0.004, 0.02))
            freq = float(rng.uniform(1.0, 4.0))
            offset = float(rng.uniform(0.0, 2.0 * np.pi))
            flux = 1.0 + amp * np.sin(2.0 * np.pi * freq * phase + offset) + rng.normal(0.0, noise_level, size=len(phase))

    g_view = bin_phase_view(phase, flux, GLOBAL_BINS, -0.5, 0.5)
    l_view = bin_phase_view(phase, flux, LOCAL_BINS, -half_win, half_win)
    return g_view, l_view


def _build_synthetic_bootstrap_dataset(
    splits_csv: str = "data/splits.csv",
    cache_dir: str = "data/star_cache",
    n_synthetic: int = 420,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a training/validation dataset from real cached stars + synthetic bootstrap curves."""
    rng = np.random.default_rng(seed)
    g_real, l_real, y_real, s_real = _assemble_cached_arrays(
        cache_dir=cache_dir, splits_csv=splits_csv
    )

    periods = [5.0, 12.5, 24.0]
    durations = [2.5, 4.0, 6.5]
    if Path(splits_csv).exists():
        df = pd.read_csv(splits_csv)
        valid_p = pd.to_numeric(df.get("koi_period"), errors="coerce").dropna()
        valid_d = pd.to_numeric(df.get("koi_duration"), errors="coerce").dropna()
        if len(valid_p) > 0:
            periods = valid_p.clip(0.5, 120.0).tolist()
        if len(valid_d) > 0:
            durations = valid_d.clip(0.8, 14.0).tolist()

    g_syn: List[np.ndarray] = []
    l_syn: List[np.ndarray] = []
    y_syn: List[int] = []
    s_syn: List[str] = []

    for i in range(n_synthetic):
        label = int(i % 2)
        p = float(rng.choice(periods))
        d = float(rng.choice(durations))
        gv, lv = _synthesize_sample(label, p, d, rng)
        g_syn.append(gv)
        l_syn.append(lv)
        y_syn.append(label)
        s_syn.append("val" if (i % 5 == 0) else "train")

    g_all = np.concatenate([g_real, np.asarray(g_syn, dtype=np.float32)], axis=0) if len(g_real) > 0 else np.asarray(g_syn, dtype=np.float32)
    l_all = np.concatenate([l_real, np.asarray(l_syn, dtype=np.float32)], axis=0) if len(l_real) > 0 else np.asarray(l_syn, dtype=np.float32)
    y_all = np.concatenate([y_real, np.asarray(y_syn, dtype=np.int64)], axis=0) if len(y_real) > 0 else np.asarray(y_syn, dtype=np.int64)
    s_all = np.concatenate([s_real, np.asarray(s_syn, dtype=str)], axis=0) if len(s_real) > 0 else np.asarray(s_syn, dtype=str)
    return g_all, l_all, y_all, s_all


def train_and_save(
    mode: str = "synthetic_bootstrap",
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 1e-3,
    model_out: str = "models/best_model.pt",
    metrics_out: str = "models/metrics.json",
    seed: int = 42,
) -> Dict[str, Any]:
    """Train ExoplanetDualCNN and save checkpoint + validation metrics."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if mode == "cached":
        g_all, l_all, y_all, s_all = _assemble_cached_arrays()
        if len(y_all) < 10:
            raise ValueError(
                f"Only {len(y_all)} cached stars found. Expand data/star_cache/ or run `--mode synthetic_bootstrap`."
            )
    elif mode == "synthetic_bootstrap":
        g_all, l_all, y_all, s_all = _build_synthetic_bootstrap_dataset(seed=seed)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    train_mask = s_all == "train"
    val_mask = (s_all == "val") | (s_all == "test")
    if not val_mask.any() or not train_mask.any():
        # Deterministic 80/20 split fallback
        n = len(y_all)
        idx = np.random.default_rng(seed).permutation(n)
        cut = max(1, int(0.8 * n))
        train_idx, val_idx = idx[:cut], idx[cut:]
    else:
        train_idx = np.where(train_mask)[0]
        val_idx = np.where(val_mask)[0]

    train_ds = TensorDataset(
        torch.from_numpy(g_all[train_idx]).unsqueeze(1),
        torch.from_numpy(l_all[train_idx]).unsqueeze(1),
        torch.from_numpy(y_all[train_idx]).float(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    g_val_t = torch.from_numpy(g_all[val_idx]).unsqueeze(1)
    l_val_t = torch.from_numpy(l_all[val_idx]).unsqueeze(1)
    y_val = y_all[val_idx]

    model = ExoplanetDualCNN(num_outputs=1)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_auc = -1.0
    best_state: Optional[Dict[str, Any]] = None
    best_probs: Optional[np.ndarray] = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for g_b, l_b, y_b in train_loader:
            optimizer.zero_grad()
            logits = model(g_b, l_b).view(-1)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y_b)

        model.eval()
        with torch.no_grad():
            val_logits = model(g_val_t, l_val_t).view(-1)
            val_probs = torch.sigmoid(val_logits).numpy()

        auc = float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else 0.5
        if auc >= best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_probs = val_probs.copy()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            avg_loss = total_loss / max(1, len(train_idx))
            print(f"Epoch {epoch:02d}/{epochs} | train_loss={avg_loss:.4f} | val_auc={auc:.4f}", flush=True)

    assert best_state is not None and best_probs is not None
    out_model_path = Path(model_out)
    out_model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "mode": mode,
            "global_bins": GLOBAL_BINS,
            "local_bins": LOCAL_BINS,
        },
        out_model_path,
    )

    threshold_curve: List[Dict[str, float]] = []
    for th in np.round(np.arange(0.10, 0.91, 0.05), 2):
        preds = (best_probs >= th).astype(int)
        threshold_curve.append(
            {
                "threshold": float(th),
                "precision": round(float(precision_score(y_val, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_val, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_val, preds, zero_division=0)), 4),
            }
        )

    preds_05 = (best_probs >= 0.5).astype(int)
    metrics_payload: Dict[str, Any] = {
        "mode": mode,
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "roc_auc": round(float(best_auc), 4),
        "precision": round(float(precision_score(y_val, preds_05, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, preds_05, zero_division=0)), 4),
        "f1": round(float(f1_score(y_val, preds_05, zero_division=0)), 4),
        "threshold_curve": threshold_curve,
    }

    out_metrics_path = Path(metrics_out)
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with out_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"Saved checkpoint to {out_model_path} and metrics to {out_metrics_path}", flush=True)
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ExoplanetDualCNN on cached or bootstrap data.")
    parser.add_argument(
        "--mode",
        choices=["cached", "synthetic_bootstrap"],
        default="synthetic_bootstrap",
        help="Training data mode.",
    )
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_and_save(
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
