"""Identify two-date anomalously hot grids relative to a land-cover baseline.

The baseline deliberately excludes water variables.  Water proximity is then
tested as an explanatory clue for residual heat, not used to define it.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "data" / "processed" / "shenzhen_heat_equity_grid.csv"
SECOND = ROOT / "data" / "processed" / "landsat_20230712_grid.csv"
OUT = ROOT / "meaningful_analysis" / "two_date_anomaly_heat"
BASELINE = ["ndvi", "impervious_surface_ratio", "elevation_m", "log_pop_density"]


def style():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def groups(d):
    return (d.utm_x_m // 3000).astype(int).astype(str) + "_" + (d.utm_y_m // 3000).astype(int).astype(str)


def oof_baseline(d):
    """Spatial OOF expected temperature: no coordinates or water variables."""
    prediction = np.full(len(d), np.nan)
    for fold, (train, test) in enumerate(GroupKFold(n_splits=5).split(d[BASELINE], d.observed_LST, groups(d)), 1):
        model = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=.8, random_state=20261207 + fold, n_jobs=-1)
        model.fit(d.iloc[train][BASELINE], d.iloc[train].observed_LST)
        prediction[test] = model.predict(d.iloc[test][BASELINE])
    out = d.copy()
    out["expected_lst_c"] = prediction
    out["positive_residual_c"] = out.observed_LST - out.expected_lst_c
    out["baseline_oof_mae_c"] = mean_absolute_error(out.observed_LST, prediction)
    out["baseline_oof_r2"] = r2_score(out.observed_LST, prediction)
    return out


def water_distance(d):
    """Distance from grid centre to a grid containing at least 20% water."""
    water = d.loc[d.water_ratio.ge(.2), ["utm_x_m", "utm_y_m"]].dropna().to_numpy()
    if not len(water):
        raise ValueError("没有满足 water_ratio >= 0.2 的水体网格，无法计算距水体距离。")
    tree = cKDTree(water)
    distance, _ = tree.query(d[["utm_x_m", "utm_y_m"]].to_numpy())
    return distance


def main():
    OUT.mkdir(parents=True, exist_ok=True); style()
    raw = pd.read_csv(FIRST)
    raw["log_pop_density"] = np.log1p(raw.pop_density_per_km2)
    cols = ["grid_id", "longitude", "latitude", "utm_x_m", "utm_y_m", "ndvi", "impervious_surface_ratio", "elevation_m", "pop_density_per_km2", "log_pop_density", "water_ratio", "observed_LST"]
    june = raw[cols].copy(); june["date"] = "2023-06-02"
    july_scene = pd.read_csv(SECOND)[["grid_id", "observed_LST", "ndvi"]]
    july = raw.drop(columns=["observed_LST", "ndvi"]).merge(july_scene, on="grid_id", how="inner")[cols].copy(); july["date"] = "2023-07-12"
    scenes = []
    for scene in (june, july):
        clean = scene.dropna(subset=BASELINE + ["observed_LST"]).copy()
        clean = clean.loc[clean.observed_LST.between(0, 80)].reset_index(drop=True)
        clean["distance_to_water_m"] = water_distance(clean)
        scenes.append(oof_baseline(clean))
    june, july = scenes
    paired = june[["grid_id", "longitude", "latitude", "ndvi", "impervious_surface_ratio", "elevation_m", "pop_density_per_km2", "water_ratio", "distance_to_water_m", "observed_LST", "expected_lst_c", "positive_residual_c"]].rename(columns={"observed_LST":"lst_june", "expected_lst_c":"expected_june", "positive_residual_c":"residual_june"}).merge(
        july[["grid_id", "observed_LST", "expected_lst_c", "positive_residual_c"]].rename(columns={"observed_LST":"lst_july", "expected_lst_c":"expected_july", "positive_residual_c":"residual_july"}), on="grid_id", how="inner")
    paired["june_anomalous_hot"] = paired.residual_june >= paired.residual_june.quantile(.9)
    paired["july_anomalous_hot"] = paired.residual_july >= paired.residual_july.quantile(.9)
    paired["anomaly_class"] = np.select(
        [paired.june_anomalous_hot & paired.july_anomalous_hot, paired.june_anomalous_hot | paired.july_anomalous_hot],
        ["两景均异常偏热", "仅一景异常偏热"], default="两景均非异常偏热"
    )
    paired.to_csv(OUT / "paired_two_date_anomalous_heat_grids.csv", index=False, encoding="utf-8-sig")
    profile = paired.groupby("anomaly_class").agg(
        grid_count=("grid_id", "size"), median_residual_june_c=("residual_june", "median"), median_residual_july_c=("residual_july", "median"), median_distance_to_water_m=("distance_to_water_m", "median"), median_water_fraction=("water_ratio", "median"), median_ndvi=("ndvi", "median"), median_impervious_fraction=("impervious_surface_ratio", "median"), median_pop_density=("pop_density_per_km2", "median")
    ).reset_index()
    water_presence = paired.assign(has_water=paired.water_ratio.gt(0)).groupby("anomaly_class", as_index=False).agg(share_within_grid_water=("has_water", "mean"))
    profile = profile.merge(water_presence, on="anomaly_class", how="left")
    profile.to_csv(OUT / "two_date_anomalous_heat_profiles.csv", index=False, encoding="utf-8-sig")
    metrics = pd.DataFrame([
        {"date": "2023-06-02", "modeling_grid_count": len(june), "baseline_oof_mae_c": june.baseline_oof_mae_c.iloc[0], "baseline_oof_r2": june.baseline_oof_r2.iloc[0]},
        {"date": "2023-07-12", "modeling_grid_count": len(july), "baseline_oof_mae_c": july.baseline_oof_mae_c.iloc[0], "baseline_oof_r2": july.baseline_oof_r2.iloc[0]},
    ])
    metrics.to_csv(OUT / "baseline_model_metrics.csv", index=False, encoding="utf-8-sig")

    # Map: residual hotspots, which differ from ordinary high-LST areas.
    colors = {"两景均非异常偏热":"#d9d9d9", "仅一景异常偏热":"#fdae61", "两景均异常偏热":"#b2182b"}
    fig, ax = plt.subplots(figsize=(7.6, 7.2), dpi=220)
    for label in ["两景均非异常偏热", "仅一景异常偏热", "两景均异常偏热"]:
        part = paired.loc[paired.anomaly_class.eq(label)]
        ax.scatter(part.longitude, part.latitude, s=4 if label != "两景均异常偏热" else 11, marker="s", c=colors[label], linewidths=0, label=f"{label}（n={len(part):,}）")
    ax.set(title="两日期初步重复“异常偏热”网格\n高于NDVI、硬化、海拔和人口密度所预测的温度", xlabel="经度", ylabel="纬度")
    ax.legend(loc="lower left", frameon=True); ax.set_aspect("equal", adjustable="box")
    fig.text(.5, .01, "异常偏热＝各日期空间留出预测残差前10%；两景结果仅为初步线索。", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(OUT / "figure_01_two_date_anomalous_heat_map.png", bbox_inches="tight"); plt.close(fig)

    # Mechanism clue: proximity to water, deliberately not in the baseline model.
    order = ["两景均非异常偏热", "仅一景异常偏热", "两景均异常偏热"]
    display = profile.set_index("anomaly_class").reindex(order)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.9), dpi=220)
    axes[0].bar(range(3), display.median_distance_to_water_m / 1000, color=[colors[x] for x in order])
    axes[0].set(xticks=range(3), xticklabels=["非异常", "仅一景异常", "两景异常"], ylabel="距水体中位距离（km）", title="距水体距离")
    axes[1].bar(range(3), display.share_within_grid_water, color=[colors[x] for x in order])
    axes[1].set(xticks=range(3), xticklabels=["非异常", "仅一景异常", "两景异常"], ylabel="含任意水体的网格占比", title="网格内部是否含水体")
    fig.suptitle("异常热区的水体特征：初步机制线索", y=1.02, fontsize=15)
    fig.text(.5, -.02, "水体未纳入基线模型；这是描述性比较，不等同于水体的因果冷却效应。", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "figure_02_anomalous_heat_water_profile.png", bbox_inches="tight"); plt.close(fig)

    repeated = int((paired.anomaly_class == "两景均异常偏热").sum())
    notes = [
        "# 两日期异常热区识别：初步结果", "",
        "## 研究问题", "在NDVI、不透水面、海拔和人口密度相近时，哪些网格仍实际温度偏高？", "",
        "## 定义", "对每个日期分别以空间分块交叉验证得到预期LST。异常偏热为实际LST减预期LST的前10%。水体变量不参与基线模型，仅用于解释残差差异。", "",
        f"- 配对网格：{len(paired):,}", f"- 两景均异常偏热网格：{repeated:,}", "- 这不是因果识别，也不是夏季持续热点；需要至少第三景确认。", "",
        "## 下一步", "接入道路密度、建筑密度/高度、距海距离或反照率，检验哪些建成环境因素解释这些异常残差。",
    ]
    (OUT / "README.md").write_text("\n".join(notes), encoding="utf-8")
    print(metrics.to_string(index=False)); print(profile.to_string(index=False)); print(f"Wrote anomaly analysis to {OUT}")


if __name__ == "__main__":
    main()

