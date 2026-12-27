"""Dual-view 1D CNN model definition, checkpoint loading, and graceful fallback inference."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json

import numpy as np

try:
    import torch
    import torch.nn as nn
    from src.model import ExoplanetDualCNN
    DualViewCNN = ExoplanetDualCNN
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    TORCH_AVAILABLE = False

    class ExoplanetDualCNN:  # type: ignore
        """Placeholder when PyTorch is not installed."""

        def __init__(self, num_outputs: int = 1) -> None:
            raise RuntimeError("PyTorch is not installed.")

    DualViewCNN = ExoplanetDualCNN


def load_model(model_path: str = "models/best_model.pt") -> Tuple[Optional[Any], Dict[str, Any]]:
    """Load the trained DualViewCNN from disk, or return a clear fallback status."""
    path = Path(model_path)
    status: Dict[str, Any] = {
        "model_path": str(path),
        "loaded": False,
        "mode": "demo_heuristic",
        "message": "",
        "torch_available": TORCH_AVAILABLE,
    }

    if not path.exists():
        status["message"] = (
            f"Checkpoint `{path}` not found. Running in Cached-Demo / Heuristic Mode. "
            "Train your model and save it to `models/best_model.pt` to enable CNN inference."
        )
        return None, status

    if not TORCH_AVAILABLE:
        status["message"] = (
            f"Found `{path}`, but PyTorch (`torch`) is not installed in this Python environment. "
            "Running in Cached-Demo / Heuristic Mode."
        )
        return None, status

    try:
        checkpoint = torch.load(path, map_location="cpu")
        if isinstance(checkpoint, nn.Module):
            checkpoint.eval()
            status["loaded"] = True
            status["mode"] = "cnn"
            status["message"] = f"Loaded PyTorch nn.Module from `{path}`."
            return checkpoint, status

        state_dict = None
        if isinstance(checkpoint, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    state_dict = checkpoint[key]
                    break
            if state_dict is None and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
                state_dict = checkpoint

        if state_dict is None:
            status["message"] = (
                f"Unrecognized checkpoint format in `{path}`. Falling back to Demo Heuristic Mode."
            )
            return None, status

        # Detect output head size (1 logit vs 2 logits)
        last_weight_keys = [k for k in state_dict.keys() if k.endswith("weight")]
        num_outputs = 1
        if last_weight_keys:
            last_w = state_dict[last_weight_keys[-1]]
            if hasattr(last_w, "shape") and len(last_w.shape) >= 1 and last_w.shape[0] == 2:
                num_outputs = 2

        model = DualViewCNN(num_outputs=num_outputs)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        status["loaded"] = True
        status["mode"] = "cnn"
        status["message"] = f"Loaded DualViewCNN weights from `{path}` ({num_outputs}-output head)."
        return model, status
    except Exception as exc:
        status["message"] = (
            f"Could not load `{path}` ({exc}). Falling back to Demo Heuristic Mode."
        )
        return None, status


def _heuristic_planet_probability(global_view: np.ndarray, local_view: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Compute a transparent, deterministic heuristic score when best_model.pt is unavailable."""
    g = np.asarray(global_view, dtype=np.float32)
    l = np.asarray(local_view, dtype=np.float32)

    mid = len(l) // 2
    in_transit = l[max(0, mid - 5) : min(len(l), mid + 6)]
    out_left = l[: max(1, mid - 10)]
    out_right = l[min(len(l) - 1, mid + 10) :]
    baseline = np.concatenate([out_left, out_right])

    baseline_med = float(np.median(baseline)) if len(baseline) > 0 else 0.0
    baseline_std = float(np.std(baseline)) if len(baseline) > 1 else 0.5
    transit_min = float(np.min(in_transit)) if len(in_transit) > 0 else 0.0
    depth = max(0.0, baseline_med - transit_min)
    snr = depth / max(baseline_std, 0.15)

    # Check for secondary eclipse in global view away from phase 0
    g_mid = len(g) // 2
    off_center = np.concatenate([g[: max(1, g_mid - 25)], g[min(len(g), g_mid + 25) :]])
    secondary_dip = max(0.0, float(np.median(off_center)) - float(np.min(off_center))) if len(off_center) > 0 else 0.0

    # Check U-shape vs V-shape in local transit core
    core = l[max(0, mid - 3) : min(len(l), mid + 4)]
    flatness = 1.0 - min(1.0, float(np.std(core)) / max(depth, 1e-3)) if len(core) > 1 else 0.5

    raw_score = 0.35 * np.tanh(snr / 3.0) + 0.35 * flatness - 0.30 * np.tanh(secondary_dip / 2.0) + 0.30
    prob_confirmed = float(np.clip(raw_score, 0.05, 0.95))

    diagnostics = {
        "normalized_depth": round(depth, 3),
        "local_snr": round(snr, 2),
        "secondary_dip": round(secondary_dip, 3),
        "core_flatness": round(flatness, 3),
    }
    return prob_confirmed, diagnostics


def predict_star(
    model: Optional[Any],
    global_view: np.ndarray,
    local_view: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Run inference on a single star's (global_view, local_view) pair."""
    g = np.asarray(global_view, dtype=np.float32)
    l = np.asarray(local_view, dtype=np.float32)

    _, diagnostics = _heuristic_planet_probability(g, l)

    if model is not None and TORCH_AVAILABLE:
        with torch.no_grad():
            g_t = torch.from_numpy(g).unsqueeze(0).unsqueeze(0)
            l_t = torch.from_numpy(l).unsqueeze(0).unsqueeze(0)
            logits = model(g_t, l_t)
            if logits.shape[-1] == 2:
                probs = torch.softmax(logits, dim=-1)[0]
                prob_confirmed = float(probs[1].item())
            else:
                prob_confirmed = float(torch.sigmoid(logits.view(-1)[0]).item())
        inference_source = "ExoplanetDualCNN (models/best_model.pt)"
    else:
        prob_confirmed, diagnostics = _heuristic_planet_probability(g, l)
        inference_source = "Demo Heuristic Fallback (best_model.pt not loaded)"

    prob_false_positive = float(1.0 - prob_confirmed)
    predicted_label = "CONFIRMED PLANET" if prob_confirmed >= threshold else "FALSE POSITIVE"

    return {
        "prob_confirmed": prob_confirmed,
        "prob_false_positive": prob_false_positive,
        "predicted_label": predicted_label,
        "threshold": float(threshold),
        "inference_source": inference_source,
        "diagnostics": diagnostics,
    }


def load_validation_metrics(
    metrics_path: str = "models/metrics.json",
) -> Optional[Dict[str, Any]]:
    """Load optional validation metrics or per-threshold precision/recall curve if present."""
    for candidate in (metrics_path, "outputs/val_metrics.json"):
        path = Path(candidate)
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return None


def compute_threshold_metrics(
    val_metrics: Optional[Dict[str, Any]],
    threshold: float,
) -> Dict[str, Any]:
    """Return precision/recall notes at the given threshold, using val_metrics if available."""
    if val_metrics and isinstance(val_metrics.get("threshold_curve"), list):
        curve: List[Dict[str, Any]] = val_metrics["threshold_curve"]
        if curve:
            nearest = min(curve, key=lambda item: abs(float(item.get("threshold", 0.5)) - threshold))
            return {
                "available": True,
                "precision": nearest.get("precision"),
                "recall": nearest.get("recall"),
                "f1": nearest.get("f1"),
                "note": f"Measured on validation split at cutoff ≈ {nearest.get('threshold', threshold):.2f}.",
            }

    if val_metrics and ("precision" in val_metrics or "recall" in val_metrics):
        return {
            "available": True,
            "precision": val_metrics.get("precision"),
            "recall": val_metrics.get("recall"),
            "f1": val_metrics.get("f1"),
            "note": "Validation metrics loaded from outputs/val_metrics.json (fixed evaluation threshold).",
        }

    # Qualitative trade-off guidance when no validation metrics file exists
    if threshold >= 0.70:
        note = "High cutoff: favors higher precision (fewer false positives) at the cost of lower recall."
    elif threshold <= 0.35:
        note = "Low cutoff: favors higher recall (catches more weak transits) at the cost of more false positives."
    else:
        note = "Balanced cutoff: trades off precision and recall near the 0.50 decision boundary."

    return {
        "available": False,
        "precision": None,
        "recall": None,
        "f1": None,
        "note": f"No `outputs/val_metrics.json` found. {note}",
    }
