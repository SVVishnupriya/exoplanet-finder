from pathlib import Path
import pandas as pd


def fetch_koi_sample(
    n_per_class: int = 200,
    local_csv: str = "data/cumulative_raw.csv",
    out_path: str = "data/koi_sample.csv",
) -> Path:
    local_path = Path(local_csv)
    if not local_path.exists():
        raise FileNotFoundError(
            f"Missing {local_path}. Move your downloaded cumulative CSV there first."
        )

    df = pd.read_csv(local_path, comment="#")

    needed = [
        "kepid",
        "kepoi_name",
        "koi_period",
        "koi_time0bk",
        "koi_duration",
        "koi_disposition",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {local_path}: {missing}")

    df = df[needed].dropna()
    df = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])]
    df = df.drop_duplicates(subset=["kepid", "koi_disposition"])

    confirmed = df[df["koi_disposition"] == "CONFIRMED"].sample(
        n=min(n_per_class, (df["koi_disposition"] == "CONFIRMED").sum()),
        random_state=42,
    )
    false_pos = df[df["koi_disposition"] == "FALSE POSITIVE"].sample(
        n=min(n_per_class, (df["koi_disposition"] == "FALSE POSITIVE").sum()),
        random_state=42,
    )

    sample = (
        pd.concat([confirmed, false_pos], ignore_index=True)
        .assign(label=lambda d: (d["koi_disposition"] == "CONFIRMED").astype(int))
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(out, index=False)
    print(f"Saved {len(sample)} rows to {out}")
    print(sample["koi_disposition"].value_counts())
    print("Unique stars (kepid):", sample["kepid"].nunique())
    return out


if __name__ == "__main__":
    fetch_koi_sample()