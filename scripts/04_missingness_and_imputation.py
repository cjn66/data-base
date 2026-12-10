"""
04_missingness_and_imputation.py
--------------------------------------------------------------------------------
Step 4：整合真实卫星/协变量数据表、记录自然缺失清单、执行晴空样本受控插补实验并导出交付表

核心原则（对齐真实数据重建要求）：
1. 严格区分四种温度与缺失概念：
   - observed_LST: 真实 Landsat-8 观测中位数（QA 晴空像元占比 >= 50%，否则为 NaN）；
   - is_naturally_missing: 真实缺失标识（1 表示因云/云影/景外/不足 50% 导致自然缺失）；
   - evaluation_mask: 仅在晴空 observed_LST 网格中人工遮蔽 10% 或 5 折空间分块用于插补评测；
   - LST_imputed: 仅对景内因云/阴影/部分边缘缺失的网格做制图平滑填补（景外不外推，仍留空）。
2. 不再创建或使用合成的 `LST_celsius_true` 作为实证主表字段。
3. 正式统计与模型主样本仅使用 `is_naturally_missing == 0` 的真实晴空观测网格。
4. 依据最新规范移除无权威来源支撑的人工城中村热点字段 `is_urban_village`。

输出文件：
- data/processed/shenzhen_heat_equity_grid.csv
- data/processed/shenzhen_heat_equity_grid.geojson
- data/processed/shenzhen_districts_summary.csv
- data/processed/missingness_inventory.csv
- data/processed/missing_value_imputation_comparison.csv
- data/processed/imputation_split_details.csv
- data/processed/knn_k_sensitivity.csv
- data/processed/evaluation_mask_manifest.csv
--------------------------------------------------------------------------------
"""

import json
import os
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

RANDOM_SEED = 42

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID_GPKG = os.path.join(PROJECT_ROOT, "data", "intermediate", "sz_utm500_grid.gpkg")
LANDSAT_CSV = os.path.join(PROJECT_ROOT, "data", "intermediate", "landsat_grid_stats.csv")
COV_CSV = os.path.join(PROJECT_ROOT, "data", "intermediate", "covariates_grid_stats.csv")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

# 使用云掩膜无关协变量（WorldCover、NASADEM、Kontur），以便对真实云遮挡网格进行插补
KNN_FEATURES = ["utm_x_m", "utm_y_m", "vegetation_fraction", "elevation_m"]
RIDGE_FEATURES = ["vegetation_fraction", "elevation_m", "log1p_pop_density"]


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def predict_district_mean(df: pd.DataFrame, train_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
    global_mean = float(df.loc[train_idx, "observed_LST"].mean())
    dist_means = df.loc[train_idx].groupby("district")["observed_LST"].mean()
    return df.loc[eval_idx, "district"].map(dist_means).fillna(global_mean).values


def predict_ridge(df: pd.DataFrame, train_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
    scaler = StandardScaler().fit(df.loc[train_idx, RIDGE_FEATURES])
    x_tr = scaler.transform(df.loc[train_idx, RIDGE_FEATURES])
    x_ev = scaler.transform(df.loc[eval_idx, RIDGE_FEATURES])
    model = Ridge(alpha=1.0)
    model.fit(x_tr, df.loc[train_idx, "observed_LST"].values)
    return model.predict(x_ev)


def predict_knn(df: pd.DataFrame, train_idx: np.ndarray, eval_idx: np.ndarray, k: int = 5) -> np.ndarray:
    scaler = StandardScaler().fit(df.loc[train_idx, KNN_FEATURES])
    x_tr = scaler.transform(df.loc[train_idx, KNN_FEATURES])
    x_ev = scaler.transform(df.loc[eval_idx, KNN_FEATURES])
    model = KNeighborsRegressor(n_neighbors=k, weights="distance", metric="euclidean")
    model.fit(x_tr, df.loc[train_idx, "observed_LST"].values)
    return model.predict(x_ev)


def main() -> None:
    np.random.seed(RANDOM_SEED)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print("=" * 80)
    print("Step 4：汇总真实网格表、输出自然缺失清单并执行晴空受控插补实验")
    print("=" * 80)

    gdf_utm = gpd.read_file(GRID_GPKG)
    df_ls = pd.read_csv(LANDSAT_CSV)
    df_cov = pd.read_csv(COV_CSV)

    df = (
        gdf_utm.drop(columns=["geometry"])
        .merge(df_ls, on="grid_id", how="left")
        .merge(df_cov, on="grid_id", how="left")
    )
    df["city"] = "深圳市"
    df["crs"] = "EPSG:32649 (analysis) / OGC:CRS84 (GeoJSON)"
    df["is_naturally_missing"] = df["observed_LST"].isna().astype(int)
    df["log1p_pop_density"] = np.log1p(df["pop_density_per_km2"].fillna(0.0))

    # 1. 保存自然缺失清单
    miss_df = df[df["is_naturally_missing"] == 1][
        [
            "grid_id",
            "district",
            "longitude",
            "latitude",
            "grid_area_km2",
            "is_edge_cell",
            "total_landsat_pixels",
            "in_swath_pixels",
            "valid_lst_pixels",
            "valid_lst_ratio",
            "lst_missing_reason",
        ]
    ].copy()
    miss_csv = os.path.join(PROCESSED_DIR, "missingness_inventory.csv")
    miss_df.to_csv(miss_csv, index=False, encoding="utf-8-sig")
    print(f"自然缺失清单已保存: {miss_csv} (共 {len(miss_df)} 个缺失网格)")

    # 2. 晴空受控插补对比实验（在 observed_LST 与云无关协变量均完整有效的观测网格上评估）
    eval_pool_mask = (
        (df["is_naturally_missing"] == 0)
        & df["elevation_m"].notna()
        & df["vegetation_fraction"].notna()
        & df["pop_density_per_km2"].notna()
    )
    eval_indices = df[eval_pool_mask].index.values
    n_eval_pool = len(eval_indices)

    n_val = int(n_eval_pool * 0.10)
    val_indices = np.random.choice(eval_indices, size=n_val, replace=False)
    train_indices = np.setdiff1d(eval_indices, val_indices)

    km = KMeans(n_clusters=5, random_state=RANDOM_SEED, n_init=10)
    spatial_folds = km.fit_predict(df.loc[eval_indices, ["utm_x_m", "utm_y_m"]].values)

    print(f"真实晴空可评估主样本: N={n_eval_pool} | 10% 随机留出验证: N_train={len(train_indices)}, N_val={len(val_indices)}")

    # 保存 evaluation_mask 清单
    val_set = set(val_indices.tolist())
    fold_map = {int(idx): int(f + 1) for idx, f in zip(eval_indices, spatial_folds)}
    eval_manifest = pd.DataFrame(
        {
            "grid_id": df["grid_id"],
            "district": df["district"],
            "is_naturally_missing": df["is_naturally_missing"],
            "lst_missing_reason": df["lst_missing_reason"],
            "evaluation_mask_10pct": [1 if i in val_set else 0 for i in df.index],
            "spatial_cv_fold": [fold_map.get(int(i), 0) for i in df.index],
        }
    )
    eval_manifest.to_csv(os.path.join(PROCESSED_DIR, "evaluation_mask_manifest.csv"), index=False, encoding="utf-8-sig")

    # KNN k 值敏感性实验
    k_rows = []
    for k in [3, 5, 7, 10, 15]:
        p_rand = predict_knn(df, train_indices, val_indices, k=k)
        m_rand = eval_metrics(df.loc[val_indices, "observed_LST"].values, p_rand)
        f_rmses, f_maes, f_r2s = [], [], []
        for f in range(5):
            f_val = eval_indices[spatial_folds == f]
            f_tr = eval_indices[spatial_folds != f]
            pf = predict_knn(df, f_tr, f_val, k=k)
            mf = eval_metrics(df.loc[f_val, "observed_LST"].values, pf)
            f_rmses.append(mf["RMSE"])
            f_maes.append(mf["MAE"])
            f_r2s.append(mf["R2"])
        k_rows.append(
            {
                "k": k,
                "random_holdout_10pct_RMSE": m_rand["RMSE"],
                "random_holdout_10pct_MAE": m_rand["MAE"],
                "random_holdout_10pct_R2": m_rand["R2"],
                "spatial_cv5_mean_RMSE": round(float(np.mean(f_rmses)), 4),
                "spatial_cv5_std_RMSE": round(float(np.std(f_rmses)), 4),
                "spatial_cv5_mean_MAE": round(float(np.mean(f_maes)), 4),
                "spatial_cv5_mean_R2": round(float(np.mean(f_r2s)), 4),
            }
        )
    pd.DataFrame(k_rows).to_csv(os.path.join(PROCESSED_DIR, "knn_k_sensitivity.csv"), index=False, encoding="utf-8-sig")

    # 全方法分折对比
    methods = [
        ("行政区空间均值插值 (District Mean)", predict_district_mean),
        ("无云环境特征岭回归 (Ridge, veg+elev+log_pop)", predict_ridge),
        ("空间-无云特征标准化加权KNN (Spatial KNN, k=5)", lambda d, tr, ev: predict_knn(d, tr, ev, k=5)),
    ]

    detail_rows = []
    for mname, fn in methods:
        pr = fn(df, train_indices, val_indices)
        mr = eval_metrics(df.loc[val_indices, "observed_LST"].values, pr)
        detail_rows.append(
            {
                "method": mname,
                "split_scheme": "random_holdout_10pct (seed=42, evaluation_mask)",
                "fold_id": "holdout_10pct",
                "n_train": int(len(train_indices)),
                "n_eval": int(len(val_indices)),
                **mr,
            }
        )
        oof_pred = np.zeros(n_eval_pool)
        oof_true = df.loc[eval_indices, "observed_LST"].values
        for f in range(5):
            f_mask = spatial_folds == f
            f_val = eval_indices[f_mask]
            f_tr = eval_indices[~f_mask]
            pf = fn(df, f_tr, f_val)
            oof_pred[f_mask] = pf
            mf = eval_metrics(df.loc[f_val, "observed_LST"].values, pf)
            detail_rows.append(
                {
                    "method": mname,
                    "split_scheme": "spatial_block_5fold_cv (KMeans on UTM)",
                    "fold_id": f"spatial_fold_{f + 1}",
                    "n_train": int(len(f_tr)),
                    "n_eval": int(len(f_val)),
                    **mf,
                }
            )
        mp = eval_metrics(oof_true, oof_pred)
        detail_rows.append(
            {
                "method": mname,
                "split_scheme": "spatial_block_5fold_cv (KMeans on UTM)",
                "fold_id": "spatial_cv_pooled_oof",
                "n_train": int(n_eval_pool),
                "n_eval": int(n_eval_pool),
                **mp,
            }
        )

    detail_df = pd.DataFrame(detail_rows)
    detail_df.to_csv(os.path.join(PROCESSED_DIR, "imputation_split_details.csv"), index=False, encoding="utf-8-sig")

    summary_rows = []
    for mname, _ in methods:
        sub = detail_df[detail_df["method"] == mname]
        r_row = sub[sub["fold_id"] == "holdout_10pct"].iloc[0]
        s_folds = sub[sub["fold_id"].str.startswith("spatial_fold_")]
        s_pool = sub[sub["fold_id"] == "spatial_cv_pooled_oof"].iloc[0]
        summary_rows.append(
            {
                "插值算法": mname,
                "随机留出10%_样本数": int(r_row["n_eval"]),
                "随机留出10%_RMSE(℃)": r_row["RMSE"],
                "随机留出10%_MAE(℃)": r_row["MAE"],
                "随机留出10%_R2": r_row["R2"],
                "空间5折CV_均值RMSE(℃)": round(float(s_folds["RMSE"].mean()), 4),
                "空间5折CV_OOF_RMSE(℃)": s_pool["RMSE"],
                "空间5折CV_OOF_MAE(℃)": s_pool["MAE"],
                "空间5折CV_OOF_R2": s_pool["R2"],
            }
        )
    comp_df = pd.DataFrame(summary_rows)
    comp_df.to_csv(os.path.join(PROCESSED_DIR, "missing_value_imputation_comparison.csv"), index=False, encoding="utf-8-sig")
    print("\n=== 晴空受控遮蔽评估汇总（基于真实 observed_LST）===")
    print(comp_df.to_string(index=False))

    # 3. 制图/敏感性填充列 LST_imputed：
    #    仅对景内因云/云影/不足 50% 缺失且无云协变量齐全的网格填补；景外 (outside_swath) 不强行外推，保持 NaN
    in_swath_miss_mask = (
        df["lst_missing_reason"].isin(["qa_cloud_or_shadow_below_50pct", "partial_swath_below_50pct"])
        & df["elevation_m"].notna()
        & df["vegetation_fraction"].notna()
        & df["pop_density_per_km2"].notna()
    )
    in_swath_miss_idx = df[in_swath_miss_mask].index.values

    df["LST_imputed"] = df["observed_LST"].copy()
    df["LST_imputed_ridge"] = df["observed_LST"].copy()
    df["is_cartographic_imputed"] = 0

    if len(in_swath_miss_idx) > 0:
        pred_knn_miss = predict_knn(df, eval_indices, in_swath_miss_idx, k=5)
        pred_ridge_miss = predict_ridge(df, eval_indices, in_swath_miss_idx)
        df.loc[in_swath_miss_idx, "LST_imputed"] = np.round(pred_knn_miss, 3)
        df.loc[in_swath_miss_idx, "LST_imputed_ridge"] = np.round(pred_ridge_miss, 3)
        df.loc[in_swath_miss_idx, "is_cartographic_imputed"] = 1

    print(f"\n景内云/边缘缺失制图填充网格数: {len(in_swath_miss_idx)} | 景外保持 NaN 网格数: {(df['lst_missing_reason'] == 'outside_swath').sum()}")

    # 4. 派生探索性指标（严格只基于真实 observed_LST，自然缺失网格保持 NaN）
    obs_df = df[df["is_naturally_missing"] == 0]
    green_obs = obs_df[obs_df["vegetation_fraction"] >= 0.60]
    dist_green_base = green_obs.groupby("district")["observed_LST"].mean().to_dict()
    global_green_base = float(green_obs["observed_LST"].mean())

    df["district_green_baseline_lst"] = df["district"].map(dist_green_base).fillna(global_green_base).round(3)
    df["cooling_deficit_lst"] = np.where(
        df["observed_LST"].notna(),
        np.round(df["observed_LST"] - df["district_green_baseline_lst"], 3),
        np.nan,
    )
    df["heat_exposure_index"] = np.where(
        df["observed_LST"].notna(),
        np.round(np.maximum(0.0, df["observed_LST"] - 35.0) * (df["pop_density_per_km2"] / 1000.0), 3),
        np.nan,
    )

    temp_p70 = float(obs_df["observed_LST"].quantile(0.70))
    pop_p70 = float(obs_df["pop_density_per_km2"].quantile(0.70))
    print(f"主样本 (observed_LST 非空, N={len(obs_df)}) 分位数阈值: temp_p70={temp_p70:.2f}℃, pop_p70={pop_p70:.2f} 人/km²")

    def classify_tier(r: pd.Series) -> str:
        if pd.isna(r["observed_LST"]):
            return "无有效LST观测"
        ht = r["observed_LST"] >= temp_p70
        hp = r["pop_density_per_km2"] >= pop_p70
        if ht and hp:
            return "高危热暴露区 (高温+高密人口)"
        if ht and not hp:
            return "高温低密区"
        if not ht and hp:
            return "高密温和区"
        return "低热低密/生态区"

    df["vulnerability_category"] = df.apply(classify_tier, axis=1)

    # 整理输出列顺序并导出 CSV 与 GeoJSON
    out_cols = [
        "city",
        "acquisition_date",
        "source_scene_id",
        "crs",
        "grid_id",
        "cell_col",
        "cell_row",
        "district",
        "adcode",
        "is_edge_cell",
        "grid_area_m2",
        "grid_area_km2",
        "utm_x_m",
        "utm_y_m",
        "longitude",
        "latitude",
        "land_cover_type",
        "wc_valid_pixels",
        "vegetation_fraction",
        "impervious_surface_ratio",
        "water_ratio",
        "bare_soil_ratio",
        "dem_valid_pixels",
        "elevation_m",
        "elevation_median_m",
        "grid_population",
        "pop_density_per_km2",
        "total_landsat_pixels",
        "in_swath_pixels",
        "valid_lst_pixels",
        "valid_lst_ratio",
        "valid_ndvi_pixels",
        "valid_ndvi_ratio",
        "ndvi",
        "observed_LST",
        "lst_mean_c",
        "lst_std_c",
        "is_naturally_missing",
        "lst_missing_reason",
        "LST_imputed",
        "LST_imputed_ridge",
        "is_cartographic_imputed",
        "district_green_baseline_lst",
        "cooling_deficit_lst",
        "heat_exposure_index",
        "vulnerability_category",
    ]
    df_out = df[out_cols].copy()

    final_csv = os.path.join(PROCESSED_DIR, "shenzhen_heat_equity_grid.csv")
    df_out.to_csv(final_csv, index=False, encoding="utf-8-sig")
    print(f"主数据集 CSV 已保存: {final_csv} ({df_out.shape[0]} 行 × {df_out.shape[1]} 列)")

    gdf_out = gpd.GeoDataFrame(df_out, geometry=gdf_utm.geometry, crs="EPSG:32649").to_crs("EPSG:4326")
    final_geojson = os.path.join(PROCESSED_DIR, "shenzhen_heat_equity_grid.geojson")
    gdf_out.to_file(final_geojson, driver="GeoJSON")
    print(f"GIS 多边形 GeoJSON 已保存: {final_geojson}")

    # 行政区汇总表（区分全区网格面积/人口与真实 observed_LST 主样本统计）
    dist_all = df_out.groupby("district").agg(
        网格总数=("grid_id", "count"),
        完整格数=("is_edge_cell", lambda s: int((s == 0).sum())),
        边缘裁剪格数=("is_edge_cell", lambda s: int((s == 1).sum())),
        覆盖面积_km2=("grid_area_km2", "sum"),
        总人口_万人=("grid_population", lambda s: s.sum() / 10000.0),
        平均人口密度_人每平方公里=("pop_density_per_km2", "mean"),
        平均植被比例=("vegetation_fraction", "mean"),
        平均不透水面比例=("impervious_surface_ratio", "mean"),
        平均海拔_m=("elevation_m", "mean"),
    )
    dist_obs = df_out[df_out["is_naturally_missing"] == 0].groupby("district").agg(
        有效LST观测格数=("grid_id", "count"),
        平均observed_LST_C=("observed_LST", "mean"),
        中位observed_LST_C=("observed_LST", "median"),
        平均NDVI=("ndvi", "mean"),
        平均热暴露指数=("heat_exposure_index", "mean"),
    )
    dist_summary = dist_all.join(dist_obs).reset_index()
    for col in dist_summary.columns:
        if col in ("district", "网格总数", "完整格数", "边缘裁剪格数", "有效LST观测格数"):
            continue
        dist_summary[col] = dist_summary[col].round(3 if "比例" in col or "NDVI" in col else 2)

    summary_csv = os.path.join(PROCESSED_DIR, "shenzhen_districts_summary.csv")
    dist_summary.sort_values(by="平均observed_LST_C", ascending=False).to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print(f"行政区宏观汇总表已保存: {summary_csv}\n")


if __name__ == "__main__":
    main()
