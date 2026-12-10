"""Select a defensible primary temperature model using spatial CV only.

This is deliberately a compact, course-appropriate model ladder:
1. Ridge: linear baseline.
2. Spline additive regression: interpretable nonlinear response curves.
3. Random forest: nonlinear interactions and threshold effects.
4. Histogram gradient boosting: a second nonlinear benchmark.

All candidates see precisely the same three pre-event spatial predictors and
are assessed on held-out 3 km spatial blocks.  No coordinate, LST-derived, or
hand-drawn hotspot feature is admitted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


FEATURES = ["ndvi", "impervious_surface_ratio", "elevation_m", "log_pop_density"]
TARGET = "observed_LST"


def model_ladder() -> dict[str, object]:
    return {
        "ridge_linear_baseline": Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=5.0))]),
        "spline_additive": Pipeline([
            ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False, extrapolation="linear")),
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=8.0)),
        ]),
        "random_forest": RandomForestRegressor(
            n_estimators=500, min_samples_leaf=5, max_features=.8, random_state=20261130, n_jobs=-1
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            learning_rate=.05, max_iter=350, max_leaf_nodes=15, l2_regularization=2.0, random_state=20261130
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(args.input)
    data = raw.loc[raw["is_naturally_missing"].eq(0)].copy()
    data["log_pop_density"] = np.log1p(data["pop_density_per_km2"])
    data = data.dropna(subset=FEATURES + [TARGET]).copy()
    groups = (data["utm_x_m"] // 3000).astype(int).astype(str) + "_" + (data["utm_y_m"] // 3000).astype(int).astype(str)
    X, y = data[FEATURES], data[TARGET]
    cv = GroupKFold(n_splits=5)
    metric_rows, prediction_rows = [], []

    for name, candidate in model_ladder().items():
        oof = np.full(len(data), np.nan)
        for fold, (train, test) in enumerate(cv.split(X, y, groups), start=1):
            candidate.fit(X.iloc[train], y.iloc[train])
            pred = candidate.predict(X.iloc[test])
            oof[test] = pred
            metric_rows.append({
                "model": name, "fold": fold, "test_grids": len(test),
                "mae_c": mean_absolute_error(y.iloc[test], pred),
                "rmse_c": mean_squared_error(y.iloc[test], pred) ** .5,
                "r2": r2_score(y.iloc[test], pred),
            })
        prediction_rows.append(pd.DataFrame({"grid_id": data["grid_id"], "model": name, "observed_lst_c": y, "oof_prediction_c": oof}))

    folds = pd.DataFrame(metric_rows)
    summary = folds.groupby("model", as_index=False).agg(
        mae_c=("mae_c", "mean"), mae_sd_c=("mae_c", "std"), rmse_c=("rmse_c", "mean"), r2=("r2", "mean")
    ).sort_values("mae_c")
    best = summary.iloc[0]
    runner_up = summary.iloc[1]
    decision = pd.DataFrame([{
        "selected_primary_model": best["model"],
        "selection_rule": "lowest mean MAE across identical 3 km spatial five-fold validation",
        "best_mae_c": best["mae_c"],
        "runner_up": runner_up["model"],
        "mae_margin_c": runner_up["mae_c"] - best["mae_c"],
        "modeling_grids": len(data),
        "spatial_blocks": groups.nunique(),
        "features": ", ".join(FEATURES),
    }])
    folds.to_csv(out / "spatial_cv_model_folds.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "spatial_cv_model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(prediction_rows, ignore_index=True).to_csv(out / "spatial_cv_oof_predictions.csv", index=False, encoding="utf-8-sig")
    decision.to_csv(out / "primary_model_decision.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(decision.to_string(index=False))


if __name__ == "__main__":
    main()
