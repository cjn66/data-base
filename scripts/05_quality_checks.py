"""
05_quality_checks.py
--------------------------------------------------------------------------------
Step 5：全流程真实数据质量自检、合规空间分块 CV 基线验证与探索性看板图输出

核查内容：
1. 网格唯一性、EPSG:32649 严格 500m×500m 与边界裁剪真实面积核查；
2. WorldCover 真实有效像元分母（非硬编码 2500）及四类互斥比例和 == 1.000 核查；
3. 人口总量守恒与人口密度 = grid_population / grid_area_km2 核查；
4. Landsat QA 缺失与自然缺失清单一致性核查；
5. CSV 与 GeoJSON 属性完全一致核查；
6. 严格按合规模型规则（仅 is_naturally_missing == 0、因变量 observed_LST、
   特征 [ndvi, elevation_m, log1p(pop_density_per_km2)]，排除坐标/派生 LST/互补成分）
   执行 5 折空间分块交叉验证基线检验（Ridge + RandomForest 对照）；
7. 基于真实 observed_LST 主样本绘制 4 合 1 探索性空间分析看板图。
--------------------------------------------------------------------------------
"""

import os
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
FINAL_CSV = os.path.join(PROCESSED_DIR, "shenzhen_heat_equity_grid.csv")
FINAL_GEOJSON = os.path.join(PROCESSED_DIR, "shenzhen_heat_equity_grid.geojson")
COMP_CSV = os.path.join(PROCESSED_DIR, "missing_value_imputation_comparison.csv")
MISS_CSV = os.path.join(PROCESSED_DIR, "missingness_inventory.csv")
CV_OUT_CSV = os.path.join(PROCESSED_DIR, "primary_sample_spatial_cv_baseline.csv")
FIG_OUT = os.path.join(PROCESSED_DIR, "eda_preview_shenzhen_uhi.png")


def main() -> None:
    print("=" * 80)
    print("Step 5：真实数据自动化质量审计、合规空间交叉验证与探索性看板生成")
    print("=" * 80)

    df = pd.read_csv(FINAL_CSV)
    n_rows = len(df)

    # 1. 网格唯一性与真实面积核查
    print("\n>>> [核查 1] 网格唯一性与严格 500m×500m / 边界裁剪面积:")
    assert df["grid_id"].nunique() == n_rows, "grid_id 存在重复！"
    assert len(df.drop_duplicates(subset=["cell_col", "cell_row"])) == n_rows, "行列索引重复！"
    full_cells = df[df["is_edge_cell"] == 0]
    assert np.allclose(full_cells["grid_area_km2"], 0.25, atol=1e-6), "完整格面积非 0.25 km²！"
    edge_cells = df[df["is_edge_cell"] == 1]
    assert (edge_cells["grid_area_km2"] < 0.25).all() and (edge_cells["grid_area_km2"] > 0).all()
    print(f" - 总网格数: {n_rows} (完整格: {len(full_cells)}, 边缘裁剪格: {len(edge_cells)})")
    print(f" - 完整格面积恒为 0.250000 km²，边缘格面积范围: {edge_cells['grid_area_km2'].min():.6f} ~ {edge_cells['grid_area_km2'].max():.6f} km² [PASS]")

    # 2. WorldCover 真实分母与互斥求和核查
    print("\n>>> [核查 2] WorldCover 真实像元分母与四分类互斥求和:")
    wc_valid = df[df["wc_valid_pixels"] > 0]
    r_sum = (
        wc_valid["vegetation_fraction"]
        + wc_valid["impervious_surface_ratio"]
        + wc_valid["water_ratio"]
        + wc_valid["bare_soil_ratio"]
    )
    max_dev = float(np.abs(r_sum - 1.0).max())
    assert max_dev < 0.002, f"土地覆被比例和偏离 1.0: {max_dev}"
    assert (wc_valid["wc_valid_pixels"] != 2500).any(), "分母不应全部硬编码为 2500！"
    print(f" - wc_valid_pixels 范围: {wc_valid['wc_valid_pixels'].min()} ~ {wc_valid['wc_valid_pixels'].max()}")
    print(f" - 四分类比例和最大偏离 1.0: {max_dev:.6f} [PASS]")

    # 3. 人口密度与真实面积自洽核查
    print("\n>>> [核查 3] 人口与真实裁剪面积自洽核查:")
    pop_calc = df["grid_population"] / df["grid_area_km2"]
    pop_err = float(np.abs(df["pop_density_per_km2"] - pop_calc).max())
    assert pop_err < 0.05, f"pop_density_per_km2 与 grid_population/grid_area_km2 偏离过大: {pop_err}"
    print(f" - 深圳市域总人口汇总: {df['grid_population'].sum():,.0f} 人 | 密度换算最大偏差: {pop_err:.4f} 人/km² [PASS]")

    # 4. 自然缺失与插补隔离核查
    print("\n>>> [核查 4] 自然缺失清单与主观测列隔离核查:")
    miss_inv = pd.read_csv(MISS_CSV)
    n_nat_miss = int((df["is_naturally_missing"] == 1).sum())
    assert n_nat_miss == int(df["observed_LST"].isna().sum()) == len(miss_inv)
    assert "LST_celsius_true" not in df.columns, "真实主表不应包含模拟 LST_celsius_true！"
    assert "is_urban_village" not in df.columns, "无权威名录时不应包含人工 is_urban_village！"
    print(f" - 有效观测主样本: {n_rows - n_nat_miss} | 自然缺失: {n_nat_miss} (与缺失清单完全一致) [PASS]")

    # 5. CSV 与 GeoJSON 属性一致性核查
    print("\n>>> [核查 5] CSV 与 GeoJSON 属性一致性核查:")
    gdf = gpd.read_file(FINAL_GEOJSON)
    assert len(gdf) == n_rows
    for col in ["grid_id", "grid_area_km2", "pop_density_per_km2", "observed_LST", "is_naturally_missing", "ndvi"]:
        if pd.api.types.is_numeric_dtype(df[col]):
            diff = np.nanmax(np.abs(df[col].fillna(-9999) - gdf[col].fillna(-9999)))
            assert diff < 1e-4, f"GeoJSON 字段 {col} 不一致 (diff={diff})"
        else:
            assert (df[col] == gdf[col]).all()
    print(f" - GeoJSON 要素数 ({len(gdf)}) 与关键字段同 CSV 完全一致 [PASS]")

    # 6. 合规空间分块交叉验证基线检验（严格只用 observed_LST 非缺失主样本）
    print("\n>>> [核查 6] 真实主样本 (is_naturally_missing==0) 5 折空间分块交叉验证:")
    primary = df[
        (df["is_naturally_missing"] == 0)
        & df["ndvi"].notna()
        & df["elevation_m"].notna()
        & df["pop_density_per_km2"].notna()
    ].copy()
    primary["log1p_pop_density"] = np.log1p(primary["pop_density_per_km2"])
    features = ["ndvi", "elevation_m", "log1p_pop_density"]
    target = "observed_LST"

    km = KMeans(n_clusters=5, random_state=42, n_init=10)
    blocks = km.fit_predict(primary[["utm_x_m", "utm_y_m"]].values)
    y_all = primary[target].values

    cv_rows = []
    for model_name, builder in [
        ("Ridge (alpha=1.0)", lambda: Ridge(alpha=1.0)),
        ("RandomForest (n=100, max_depth=10)", lambda: RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
    ]:
        oof = np.zeros(len(primary))
        for f in range(5):
            va = blocks == f
            tr = ~va
            sc = StandardScaler().fit(primary.loc[tr, features])
            m = builder()
            m.fit(sc.transform(primary.loc[tr, features]), y_all[tr])
            pred = m.predict(sc.transform(primary.loc[va, features]))
            oof[va] = pred
            cv_rows.append(
                {
                    "model": model_name,
                    "fold": f"fold_{f + 1}",
                    "n_train": int(tr.sum()),
                    "n_val": int(va.sum()),
                    "RMSE_C": round(float(np.sqrt(mean_squared_error(y_all[va], pred))), 4),
                    "MAE_C": round(float(mean_absolute_error(y_all[va], pred)), 4),
                    "R2": round(float(r2_score(y_all[va], pred)), 4),
                }
            )
        cv_rows.append(
            {
                "model": model_name,
                "fold": "pooled_oof",
                "n_train": int(len(primary)),
                "n_val": int(len(primary)),
                "RMSE_C": round(float(np.sqrt(mean_squared_error(y_all, oof))), 4),
                "MAE_C": round(float(mean_absolute_error(y_all, oof)), 4),
                "R2": round(float(r2_score(y_all, oof)), 4),
            }
        )

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(CV_OUT_CSV, index=False, encoding="utf-8-sig")
    print(cv_df[cv_df["fold"] == "pooled_oof"].to_string(index=False))

    # 7. 基于真实数据的 4 合 1 探索性看板图
    print("\n正在生成真实数据 4 合 1 EDA 看板图...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=200)

    # 子图 1：真实 Landsat-8 过境地表温度空间分布（缺失单独置灰）
    miss_pts = df[df["is_naturally_missing"] == 1]
    axes[0, 0].scatter(
        miss_pts["longitude"], miss_pts["latitude"], c="#d9d9d9", s=6, alpha=0.6, label="无有效观测 (云/景外)"
    )
    sc1 = axes[0, 0].scatter(
        primary["longitude"], primary["latitude"], c=primary["observed_LST"], cmap="YlOrRd", s=7, alpha=0.9
    )
    cbar1 = fig.colorbar(sc1, ax=axes[0, 0], fraction=0.046, pad=0.04)
    cbar1.set_label("真实观测地表温度 observed_LST (℃)", fontsize=10.5)
    axes[0, 0].set_title(
        f"深圳市 Landsat-8 地表温度空间分布（主样本 N={len(primary)}）\n"
        "(LC08_L2SP_122044_20230602_02_T1 | 严格 UTM 500m×500m 网格 | 灰色为真实云/景外缺失)",
        fontsize=11,
        fontweight="bold",
    )
    axes[0, 0].set_xlabel("经度 Longitude (WGS84)", fontsize=10)
    axes[0, 0].set_ylabel("纬度 Latitude (WGS84)", fontsize=10)
    axes[0, 0].legend(loc="lower right", frameon=True, fontsize=9)
    axes[0, 0].grid(True, linestyle=":", alpha=0.4)

    # 子图 2：NDVI 与 observed_LST 探索性关系
    slope, intercept = np.polyfit(primary["ndvi"].values, primary["observed_LST"].values, 1)
    axes[0, 1].scatter(
        primary["ndvi"],
        primary["observed_LST"],
        c=primary["impervious_surface_ratio"],
        cmap="viridis",
        alpha=0.35,
        s=8,
        label="真实晴空网格",
    )
    x_line = np.linspace(primary["ndvi"].min(), primary["ndvi"].max(), 100)
    axes[0, 1].plot(x_line, slope * x_line + intercept, color="crimson", linewidth=2, label=f"线性趋势 (斜率={slope:.2f}℃/NDVI)")
    axes[0, 1].set_title(
        f"Landsat NDVI 与真实地表温度关系 (N={len(primary)})\n"
        "(单日单景探索性关联；色条表示 ESA WorldCover 硬化面比例)",
        fontsize=11,
        fontweight="bold",
    )
    axes[0, 1].set_xlabel("Landsat-8 SR NDVI", fontsize=10)
    axes[0, 1].set_ylabel("observed_LST (℃)", fontsize=10)
    axes[0, 1].legend(loc="upper right", frameon=True)
    axes[0, 1].grid(True, linestyle=":", alpha=0.4)

    # 子图 3：WorldCover 主导下垫面类型的真实 LST 箱线图
    order_types = [
        t
        for t in ["生态绿地/林地", "水体湿地", "裸地/稀疏植被", "混合城市下垫面", "建设硬化区"]
        if t in set(primary["land_cover_type"].unique())
    ]
    sns.boxplot(
        data=primary,
        x="land_cover_type",
        y="observed_LST",
        order=order_types,
        hue="land_cover_type",
        ax=axes[1, 0],
        palette="Set2",
        width=0.55,
        legend=False,
    )
    axes[1, 0].set_title(
        f"不同真实下垫面类型地表温度分布 (ESA WorldCover 2021, N={len(primary)})",
        fontsize=11,
        fontweight="bold",
    )
    axes[1, 0].set_xlabel("主导下垫面类型", fontsize=10)
    axes[1, 0].set_ylabel("observed_LST (℃)", fontsize=10)
    axes[1, 0].tick_params(axis="x", rotation=15)
    axes[1, 0].grid(True, linestyle=":", alpha=0.4, axis="y")

    # 子图 4：不透水面比例 vs 植被比例 空间/热分布或行政区对比箱线图
    dist_order = primary.groupby("district")["observed_LST"].median().sort_values(ascending=False).index.tolist()
    sns.boxplot(
        data=primary,
        x="district",
        y="observed_LST",
        order=dist_order,
        hue="district",
        ax=axes[1, 1],
        palette="YlOrRd",
        width=0.6,
        legend=False,
    )
    axes[1, 1].set_title(
        "深圳各行政区真实地表温度分布对比 (2023-06-02 单景)\n"
        "(注：龙岗区东部大鹏半岛部分位于本景条带外，详见缺失清单)",
        fontsize=11,
        fontweight="bold",
    )
    axes[1, 1].set_xlabel("行政区 (DataV 440300 标准区划)", fontsize=10)
    axes[1, 1].set_ylabel("observed_LST (℃)", fontsize=10)
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].grid(True, linestyle=":", alpha=0.4, axis="y")

    plt.tight_layout()
    plt.savefig(FIG_OUT, bbox_inches="tight")
    plt.close()
    print(f"真实数据 EDA 看板图已保存: {FIG_OUT}")
    print("Step 5 全部审计通过！\n")


if __name__ == "__main__":
    main()
