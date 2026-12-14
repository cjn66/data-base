"""Conservative validation: contiguous spatial folds plus a 3 km training buffer."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def candidates() -> dict[str, object]:
    return {
        "ridge_linear_baseline": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=5.0))]),
        "spline_additive": Pipeline([("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation="linear")), ("scale", StandardScaler()), ("model", Ridge(alpha=8.0))]),
        "random_forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=.8, random_state=20261130, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(learning_rate=.05, max_iter=350, max_leaf_nodes=15, l2_regularization=2.0, random_state=20261130),
    }


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--input", required=True); p.add_argument("--output", required=True); a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(a.input); data = data.loc[data["is_naturally_missing"].eq(0)].copy()
    data["log_pop_density"] = np.log1p(data["pop_density_per_km2"])
    features = ["ndvi", "impervious_surface_ratio", "elevation_m", "log_pop_density"]
    data = data.dropna(subset=features + ["observed_LST"]).reset_index(drop=True)
    xy = data[["utm_x_m", "utm_y_m"]].to_numpy()
    fold = KMeans(n_clusters=5, n_init=50, random_state=20261130).fit_predict(xy)
    rows, summary_rows = [], []
    for name, model in candidates().items():
        oof = np.full(len(data), np.nan)
        for f in range(5):
            test = fold == f; train_initial = ~test
            distances = NearestNeighbors(n_neighbors=1).fit(xy[test]).kneighbors(xy[train_initial], return_distance=True)[0].ravel()
            train_index = np.where(train_initial)[0][distances >= 3000]
            test_index = np.where(test)[0]
            model.fit(data.loc[train_index, features], data.loc[train_index, "observed_LST"])
            pred = model.predict(data.loc[test_index, features]); oof[test_index] = pred
            rows.append({"model": name, "fold": f + 1, "training_grids_after_3km_buffer": len(train_index), "test_grids": len(test_index), "mae_c": mean_absolute_error(data.loc[test_index, "observed_LST"], pred), "r2": r2_score(data.loc[test_index, "observed_LST"], pred)})
        summary_rows.append({"model": name, "validation": "5 contiguous spatial regions + 3km training buffer", "mae_c": mean_absolute_error(data.observed_LST, oof), "r2": r2_score(data.observed_LST, oof), "modeling_grids": len(data)})
    folds = pd.DataFrame(rows); folds.to_csv(out / "strict_buffered_spatial_folds.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(summary_rows).sort_values("mae_c")
    summary.to_csv(out / "strict_buffered_spatial_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__": main()
