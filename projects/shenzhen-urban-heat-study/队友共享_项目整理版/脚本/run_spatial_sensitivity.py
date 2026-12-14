"""Sensitivity of the selected RF model to spatial fold and buffer choices."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neighbors import NearestNeighbors


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--input", required=True); parser.add_argument("--output", required=True); args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.input); data = data.loc[data["is_naturally_missing"].eq(0)].copy()
    data["log_pop_density"] = np.log1p(data["pop_density_per_km2"])
    features = ["ndvi", "impervious_surface_ratio", "elevation_m", "log_pop_density"]
    data = data.dropna(subset=features + ["observed_LST"]).reset_index(drop=True)
    xy = data[["utm_x_m", "utm_y_m"]].to_numpy(); y = data["observed_LST"]
    rows = []
    # One fixed, documented contiguous partition keeps this check tractable;
    # the primary result itself is separately evaluated with a 500-tree model.
    for seed in (20261130,):
        folds = KMeans(n_clusters=5, n_init=50, random_state=seed).fit_predict(xy)
        for buffer_m in (0, 3000, 6000):
            oof = np.full(len(data), np.nan); train_sizes = []
            for fold in range(5):
                test = folds == fold; train_initial = ~test
                candidates = np.where(train_initial)[0]
                if buffer_m:
                    nearest = NearestNeighbors(n_neighbors=1).fit(xy[test]).kneighbors(xy[candidates], return_distance=True)[0].ravel()
                    train = candidates[nearest >= buffer_m]
                else:
                    train = candidates
                test_idx = np.where(test)[0]; train_sizes.append(len(train))
                # A smaller forest is sufficient for a sensitivity check; the
                # reported primary model remains the 500-tree model.
                model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=.8, random_state=seed + fold, n_jobs=-1)
                model.fit(data.loc[train, features], y.iloc[train]); oof[test_idx] = model.predict(data.loc[test_idx, features])
            rows.append({"partition_seed": seed, "buffer_km": buffer_m / 1000, "mae_c": mean_absolute_error(y, oof), "r2": r2_score(y, oof), "mean_training_grids": np.mean(train_sizes)})
    detail = pd.DataFrame(rows); detail.to_csv(out / "spatial_buffer_sensitivity_detail.csv", index=False, encoding="utf-8-sig")
    summary = detail.groupby("buffer_km", as_index=False).agg(mae_c_mean=("mae_c", "mean"), mae_c_sd=("mae_c", "std"), r2_mean=("r2", "mean"), r2_sd=("r2", "std"), mean_training_grids=("mean_training_grids", "mean"))
    summary.to_csv(out / "spatial_buffer_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__": main()
