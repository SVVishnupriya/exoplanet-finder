from pathlib import Path
import numpy as np
import pandas as pd


def make_star_splits(
    in_path: str = "data/koi_sample.csv",
    out_path: str = "data/splits.csv",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Path:
    df = pd.read_csv(in_path)
    rng = np.random.default_rng(seed)

    # Star-level label (majority/max) for stratified grouping
    star_labels = df.groupby("kepid")["label"].max()
    splits = {}

    for cls in [0, 1]:
        stars = star_labels[star_labels == cls].index.to_numpy()
        rng.shuffle(stars)
        n = len(stars)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)

        for s in stars[:n_train]:
            splits[s] = "train"
        for s in stars[n_train : n_train + n_val]:
            splits[s] = "val"
        for s in stars[n_train + n_val :]:
            splits[s] = "test"

    df["split"] = df["kepid"].map(splits)
    out = Path(out_path)
    df.to_csv(out, index=False)
    print(pd.crosstab(df["split"], df["koi_disposition"]))
    return out


if __name__ == "__main__":
    make_star_splits()