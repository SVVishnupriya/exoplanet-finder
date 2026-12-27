"""Phase-folding, light-curve preprocessing, and demo/cache loading utilities."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import re

import numpy as np
import pandas as pd

GLOBAL_BINS = 201
LOCAL_BINS = 61


def normalize_kepid(raw_kepid: Any) -> Optional[int]:
    """Parse a KIC identifier such as 'KIC 9674564' or '9674564' into an integer."""
    if raw_kepid is None:
        return None
    if isinstance(raw_kepid, (int, np.integer)):
        return int(raw_kepid)
    text = str(raw_kepid).strip()
    if not text:
        return None
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else None


def bin_phase_view(
    phase: np.ndarray,
    flux: np.ndarray,
    bins: int,
    p_min: float,
    p_max: float,
) -> np.ndarray:
    """Bin phase-folded flux into a fixed-length normalized 1D view."""
    phase_arr = np.asarray(phase, dtype=np.float64)
    flux_arr = np.asarray(flux, dtype=np.float64)
    mask = (
        (phase_arr >= p_min)
        & (phase_arr <= p_max)
        & np.isfinite(phase_arr)
        & np.isfinite(flux_arr)
    )
    phase_arr = phase_arr[mask]
    flux_arr = flux_arr[mask]

    if len(phase_arr) == 0:
        return np.zeros(bins, dtype=np.float32)

    edges = np.linspace(p_min, p_max, bins + 1)
    idx = np.clip(np.digitize(phase_arr, edges) - 1, 0, bins - 1)

    view = np.full(bins, np.nan, dtype=np.float32)
    for b in range(bins):
        vals = flux_arr[idx == b]
        if len(vals) > 0:
            view[b] = float(np.median(vals))

    valid = np.isfinite(view)
    if not valid.any():
        return np.zeros(bins, dtype=np.float32)

    x = np.arange(bins)
    view = np.interp(x, x[valid], view[valid]).astype(np.float32)

    med = float(np.median(view))
    view = view - med
    scale = float(np.percentile(np.abs(view), 90))
    if scale > 1e-8:
        view = view / scale
    return np.clip(view, -5.0, 5.0).astype(np.float32)


def compute_local_half_window(period: float, duration_hours: float) -> float:
    """Compute the local transit phase half-window matching build_dataset.py."""
    if period <= 0 or duration_hours <= 0:
        return 0.05
    dur_phase = (duration_hours / 24.0) / period
    return float(np.clip(dur_phase * 2.5, 0.02, 0.25))


def fold_and_bin_lightcurve(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    epoch: float,
    duration_hours: float,
    global_bins: int = GLOBAL_BINS,
    local_bins: int = LOCAL_BINS,
) -> Dict[str, Any]:
    """Fold a raw (time, flux) light curve and produce global and local binned views."""
    time_arr = np.asarray(time, dtype=np.float64)
    flux_arr = np.asarray(flux, dtype=np.float64)
    valid = np.isfinite(time_arr) & np.isfinite(flux_arr)
    time_arr = time_arr[valid]
    flux_arr = flux_arr[valid]

    if len(time_arr) == 0:
        raise ValueError("Light curve contains no finite (time, flux) points.")
    if period <= 0:
        raise ValueError("Orbital period must be positive.")

    # Normalize flux around 1.0 (or 0.0 if already zero-centered)
    med_flux = float(np.median(flux_arr))
    if abs(med_flux) > 1e-8 and med_flux > 0.1:
        norm_flux = flux_arr / med_flux
    else:
        norm_flux = flux_arr - med_flux + 1.0

    phase = ((time_arr - epoch) / period + 0.5) % 1.0 - 0.5
    half_win = compute_local_half_window(period, duration_hours)

    global_view = bin_phase_view(phase, norm_flux, global_bins, -0.5, 0.5)
    local_view = bin_phase_view(phase, norm_flux, local_bins, -half_win, half_win)

    return {
        "time": time_arr,
        "flux": norm_flux,
        "phase": phase,
        "global_view": global_view,
        "local_view": local_view,
        "global_phase_grid": np.linspace(-0.5, 0.5, global_bins),
        "local_phase_grid": np.linspace(-half_win, half_win, local_bins),
        "half_win": half_win,
    }


def parse_uploaded_csv(
    df: pd.DataFrame,
    period: float = 10.0,
    epoch: float = 132.0,
    duration_hours: float = 3.0,
) -> Dict[str, Any]:
    """Parse an uploaded CSV containing (time, flux), (phase, flux), or pre-binned views."""
    cols = {c.strip().lower(): c for c in df.columns}

    if "global_view" in cols and "local_view" in cols:
        g_vals = pd.to_numeric(df[cols["global_view"]], errors="coerce").dropna().to_numpy(dtype=np.float32)
        l_vals = pd.to_numeric(df[cols["local_view"]], errors="coerce").dropna().to_numpy(dtype=np.float32)
        if len(g_vals) != GLOBAL_BINS or len(l_vals) != LOCAL_BINS:
            raise ValueError(
                f"Pre-binned CSV must have {GLOBAL_BINS} global_view rows and {LOCAL_BINS} local_view rows."
            )
        half_win = compute_local_half_window(period, duration_hours)
        return {
            "time": None,
            "flux": None,
            "global_view": g_vals,
            "local_view": l_vals,
            "global_phase_grid": np.linspace(-0.5, 0.5, GLOBAL_BINS),
            "local_phase_grid": np.linspace(-half_win, half_win, LOCAL_BINS),
            "half_win": half_win,
            "source_note": "Uploaded pre-binned CSV",
        }

    flux_col = cols.get("flux") or cols.get("pdcsap_flux") or cols.get("sap_flux")
    time_col = cols.get("time") or cols.get("bjd") or cols.get("bkjd")
    phase_col = cols.get("phase")

    if flux_col is None:
        raise ValueError("CSV must contain a 'flux' (or 'pdcsap_flux' / 'sap_flux') column.")

    if time_col is not None:
        time_arr = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        flux_arr = pd.to_numeric(df[flux_col], errors="coerce").to_numpy(dtype=np.float64)
        result = fold_and_bin_lightcurve(time_arr, flux_arr, period, epoch, duration_hours)
        result["source_note"] = "Uploaded time-series CSV"
        return result

    if phase_col is not None:
        phase_arr = pd.to_numeric(df[phase_col], errors="coerce").to_numpy(dtype=np.float64)
        flux_arr = pd.to_numeric(df[flux_col], errors="coerce").to_numpy(dtype=np.float64)
        phase_arr = ((phase_arr + 0.5) % 1.0) - 0.5
        half_win = compute_local_half_window(period, duration_hours)
        return {
            "time": None,
            "flux": flux_arr,
            "phase": phase_arr,
            "global_view": bin_phase_view(phase_arr, flux_arr, GLOBAL_BINS, -0.5, 0.5),
            "local_view": bin_phase_view(phase_arr, flux_arr, LOCAL_BINS, -half_win, half_win),
            "global_phase_grid": np.linspace(-0.5, 0.5, GLOBAL_BINS),
            "local_phase_grid": np.linspace(-half_win, half_win, LOCAL_BINS),
            "half_win": half_win,
            "source_note": "Uploaded phase-folded CSV",
        }

    raise ValueError("CSV must contain either a 'time' column or a 'phase' column alongside 'flux'.")


def load_koi_catalog(
    splits_csv: str = "data/splits.csv",
    sample_csv: str = "data/koi_sample.csv",
) -> pd.DataFrame:
    """Load the KOI catalog from splits.csv or fall back to koi_sample.csv."""
    for path_str in (splits_csv, sample_csv):
        path = Path(path_str)
        if path.exists():
            df = pd.read_csv(path)
            if "kepid" in df.columns:
                df["kepid"] = pd.to_numeric(df["kepid"], errors="coerce").astype("Int64")
            return df
    return pd.DataFrame(
        columns=["kepid", "kepoi_name", "koi_period", "koi_time0bk", "koi_duration", "koi_disposition", "label"]
    )


def list_cached_stars(cache_dir: str = "data/star_cache") -> List[int]:
    """Return sorted list of KIC IDs available in data/star_cache/."""
    cache_path = Path(cache_dir)
    if not cache_path.exists():
        return []
    kepids: List[int] = []
    for file_path in cache_path.glob("kic_*.npz"):
        kepid = normalize_kepid(file_path.stem)
        if kepid is not None:
            kepids.append(kepid)
    return sorted(set(kepids))


def load_cached_star(
    kepid: int,
    cache_dir: str = "data/star_cache",
    catalog_df: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, Any]]:
    """Load a cached star's global_view and local_view .npz plus catalog metadata if present."""
    star_file = Path(cache_dir) / f"kic_{kepid}.npz"
    if not star_file.exists():
        return None

    data = np.load(star_file)
    global_view = np.asarray(data["global_view"], dtype=np.float32)
    local_view = np.asarray(data["local_view"], dtype=np.float32)

    meta: Dict[str, Any] = {
        "kepid": int(kepid),
        "kepoi_name": f"KIC {kepid}",
        "koi_period": None,
        "koi_time0bk": None,
        "koi_duration": None,
        "koi_disposition": "UNKNOWN",
        "split": None,
        "is_synthetic_demo": False,
        "source_note": f"Cached NPZ ({star_file})",
    }

    if catalog_df is not None and not catalog_df.empty and "kepid" in catalog_df.columns:
        matches = catalog_df[catalog_df["kepid"] == kepid]
        if not matches.empty:
            row = matches.iloc[0]
            meta.update(
                {
                    "kepoi_name": str(row.get("kepoi_name", meta["kepoi_name"])),
                    "koi_period": float(row["koi_period"]) if pd.notna(row.get("koi_period")) else None,
                    "koi_time0bk": float(row["koi_time0bk"]) if pd.notna(row.get("koi_time0bk")) else None,
                    "koi_duration": float(row["koi_duration"]) if pd.notna(row.get("koi_duration")) else None,
                    "koi_disposition": str(row.get("koi_disposition", "UNKNOWN")),
                    "split": str(row["split"]) if pd.notna(row.get("split")) else None,
                }
            )

    period = meta["koi_period"] or 10.0
    dur = meta["koi_duration"] or 3.0
    half_win = compute_local_half_window(period, dur)

    return {
        **meta,
        "time": None,
        "flux": None,
        "global_view": global_view,
        "local_view": local_view,
        "global_phase_grid": np.linspace(-0.5, 0.5, len(global_view)),
        "local_phase_grid": np.linspace(-half_win, half_win, len(local_view)),
        "half_win": half_win,
    }


def fetch_kepler_lightcurve_online(
    kepid: int,
    period: float,
    epoch: float,
    duration_hours: float,
) -> Dict[str, Any]:
    """Attempt to download and fold a Kepler light curve via lightkurve."""
    try:
        import lightkurve as lk
    except ImportError as exc:
        raise RuntimeError("lightkurve is not installed in this environment.") from exc

    search = lk.search_lightcurve(f"KIC {kepid}", mission="Kepler", author="Kepler")
    if len(search) == 0:
        raise ValueError(f"No Kepler light curves found for KIC {kepid}.")

    lc_collection = search.download_all()
    if lc_collection is None or len(lc_collection) == 0:
        raise ValueError(f"Failed to download light curve collection for KIC {kepid}.")

    lc = lc_collection.stitch().remove_nans()
    lc = lc.flatten(window_length=401).remove_outliers(sigma=6)

    time_arr = np.asarray(lc.time.value, dtype=np.float64)
    flux_arr = np.asarray(lc.flux.value, dtype=np.float64)
    folded = fold_and_bin_lightcurve(time_arr, flux_arr, period, epoch, duration_hours)
    folded["source_note"] = f"Live MAST/Lightkurve download (KIC {kepid})"
    return folded


def build_demo_star(kind: str = "confirmed") -> Dict[str, Any]:
    """Generate a deterministic, realistic synthetic demo target for offline fallback & compare mode."""
    rng = np.random.default_rng(42 if kind == "confirmed" else 99)
    time_arr = np.linspace(130.0, 210.0, 2400)

    if kind == "confirmed":
        kepid = 11442793
        kepoi_name = "DEMO-PLANET-01 (U-shaped)"
        period = 14.449
        epoch = 134.2
        duration_hours = 4.2
        disposition = "CONFIRMED (Demo)"
        half_dur_days = (duration_hours / 24.0) / 2.0
        phase_days = ((time_arr - epoch + period / 2.0) % period) - period / 2.0
        # Flat-bottomed U-shaped planetary transit
        transit = np.where(
            np.abs(phase_days) <= half_dur_days,
            -0.012 * (1.0 - (phase_days / (half_dur_days * 1.15)) ** 4),
            0.0,
        )
        flux_arr = 1.0 + transit + rng.normal(0.0, 0.0012, size=len(time_arr))
    else:
        kepid = 9990002
        kepoi_name = "DEMO-EB-02 (V-shaped + Secondary)"
        period = 3.215
        epoch = 132.5
        duration_hours = 4.8
        disposition = "FALSE POSITIVE (Demo)"
        half_dur_days = (duration_hours / 24.0) / 2.0
        phase_days = ((time_arr - epoch + period / 2.0) % period) - period / 2.0
        # Deep V-shaped primary eclipse + secondary eclipse near phase 0.5
        primary = np.where(
            np.abs(phase_days) <= half_dur_days,
            -0.045 * (1.0 - np.abs(phase_days) / half_dur_days),
            0.0,
        )
        sec_phase_days = ((time_arr - (epoch + period * 0.5) + period / 2.0) % period) - period / 2.0
        secondary = np.where(
            np.abs(sec_phase_days) <= half_dur_days * 0.85,
            -0.014 * (1.0 - np.abs(sec_phase_days) / (half_dur_days * 0.85)),
            0.0,
        )
        flux_arr = 1.0 + primary + secondary + rng.normal(0.0, 0.0018, size=len(time_arr))

    folded = fold_and_bin_lightcurve(time_arr, flux_arr, period, epoch, duration_hours)
    return {
        **folded,
        "kepid": kepid,
        "kepoi_name": kepoi_name,
        "koi_period": period,
        "koi_time0bk": epoch,
        "koi_duration": duration_hours,
        "koi_disposition": disposition,
        "split": "demo",
        "is_synthetic_demo": True,
        "source_note": "Built-in Synthetic Demo Target (for offline inspection & comparison)",
    }
