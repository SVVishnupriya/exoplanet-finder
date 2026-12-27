from pathlib import Path
from typing import Optional
import warnings
import lightkurve as lk
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _bin_phase_view(phase: np.ndarray, flux: np.ndarray, bins: int, p_min: float, p_max: float) -> np.ndarray:
    mask = (phase >= p_min) & (phase <= p_max) & np.isfinite(phase) & np.isfinite(flux)
    phase = phase[mask]
    flux = flux[mask]

    edges = np.linspace(p_min, p_max, bins + 1)
    idx = np.clip(np.digitize(phase, edges) - 1, 0, bins - 1)

    view = np.full(bins, np.nan, dtype=np.float32)
    for b in range(bins):
        vals = flux[idx == b]
        if len(vals) > 0:
            view[b] = np.median(vals)

    valid = np.isfinite(view)
    if not valid.any():
        return np.zeros(bins, dtype=np.float32)
    x = np.arange(bins)
    view = np.interp(x, x[valid], view[valid]).astype(np.float32)

    med = np.median(view)
    view = view - med
    scale = np.percentile(np.abs(view), 90)
    if scale > 1e-8:
        view = view / scale
    return np.clip(view, -5.0, 5.0).astype(np.float32)


def build_dataset(
    splits_csv: str = "data/splits.csv",
    out_npz: str = "data/dataset.npz",
    cache_dir: str = "data/star_cache",
    global_bins: int = 201,
    local_bins: int = 61,
    limit: Optional[int] = None,
) -> None:
    df = pd.read_csv(splits_csv)
    if limit is not None:
        df = df.head(limit)

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    global_list, local_list = [], []
    labels, splits, kepids, names = [], [], [], []
    skipped = 0

    total = len(df)
    for pos, (_, row) in enumerate(df.iterrows(), start=1):
        kepid = int(row["kepid"])
        period = float(row["koi_period"])
        t0 = float(row["koi_time0bk"])
        dur_hours = float(row["koi_duration"])
        star_file = cache_path / f"kic_{kepid}.npz"

        if period <= 0 or dur_hours <= 0:
            skipped += 1
            print(f"[{pos}/{total}] Skip KIC {kepid}: invalid period/duration", flush=True)
            continue

        if star_file.exists():
            cached = np.load(star_file)
            g_view = cached["global_view"]
            l_view = cached["local_view"]
            print(f"[{pos}/{total}] Cached KIC {kepid} ({row['kepoi_name']})", flush=True)
        else:
            print(f"[{pos}/{total}] Fetching KIC {kepid} ({row['kepoi_name']})...", flush=True)
            try:
                search = lk.search_lightcurve(f"KIC {kepid}", mission="Kepler", author="Kepler")
                if len(search) == 0:
                    skipped += 1
                    print(f"[{pos}/{total}] Skip KIC {kepid}: no search results", flush=True)
                    continue

                lc_collection = search.download_all()
                if lc_collection is None or len(lc_collection) == 0:
                    skipped += 1
                    print(f"[{pos}/{total}] Skip KIC {kepid}: empty download", flush=True)
                    continue

                lc = lc_collection.stitch().remove_nans()
                lc = lc.flatten(window_length=401).remove_outliers(sigma=6)

                folded = lc.fold(period=period, epoch_time=t0)
                phase = np.asarray(folded.phase.value, dtype=np.float64)
                flux = np.asarray(folded.flux.value, dtype=np.float64)
                phase = ((phase + 0.5) % 1.0) - 0.5

                g_view = _bin_phase_view(phase, flux, global_bins, -0.5, 0.5)
                dur_phase = (dur_hours / 24.0) / period
                half_win = float(np.clip(dur_phase * 2.5, 0.02, 0.25))
                l_view = _bin_phase_view(phase, flux, local_bins, -half_win, half_win)

                np.savez_compressed(star_file, global_view=g_view, local_view=l_view)
            except Exception as e:
                skipped += 1
                print(f"[{pos}/{total}] Skip KIC {kepid}: {e}", flush=True)
                continue

        global_list.append(g_view)
        local_list.append(l_view)
        labels.append(int(row["label"]))
        splits.append(str(row["split"]))
        kepids.append(kepid)
        names.append(str(row["kepoi_name"]))

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        global_view=np.asarray(global_list, dtype=np.float32),
        local_view=np.asarray(local_list, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        splits=np.asarray(splits),
        kepids=np.asarray(kepids, dtype=np.int64),
        koi_names=np.asarray(names),
    )
    print(f"Saved {len(labels)} samples to {out_path} (skipped {skipped})", flush=True)


if __name__ == "__main__":
    build_dataset()