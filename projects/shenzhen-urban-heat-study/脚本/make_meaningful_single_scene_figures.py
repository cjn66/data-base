"""Create the single-scene figure that tests the NDVI × imperviousness question.

This is intentionally labelled as a 2023-06-02 single-scene exploratory result.
It does not make a causal claim and does not substitute for the pending
multi-date stability and persistent-hotspot analyses.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "shenzhen_heat_equity_grid.csv"
OUT = ROOT / "meaningful_analysis" / "single_scene_20230602"


def set_style() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    set_style()
    cols = ["grid_id", "observed_LST", "ndvi", "impervious_surface_ratio", "elevation_m", "pop_density_per_km2"]
    data = pd.read_csv(INPUT, usecols=cols).dropna()
    data = data.loc[data["observed_LST"].between(0, 80)].copy()
    data["log_pop_density"] = np.log1p(data["pop_density_per_km2"])
    features = ["ndvi", "impervious_surface_ratio", "elevation_m", "log_pop_density"]

    model = RandomForestRegressor(
        n_estimators=500, min_samples_leaf=5, max_features=0.8,
        random_state=20261207, n_jobs=-1,
    ).fit(data[features], data["observed_LST"])

    # Conditional model surface: keep elevation and population at their medians.
    ndvi = np.linspace(data.ndvi.quantile(.02), data.ndvi.quantile(.98), 80)
    impervious = np.linspace(data.impervious_surface_ratio.quantile(.02), data.impervious_surface_ratio.quantile(.98), 80)
    xx, yy = np.meshgrid(ndvi, impervious)
    grid = pd.DataFrame({
        "ndvi": xx.ravel(),
        "impervious_surface_ratio": yy.ravel(),
        "elevation_m": data.elevation_m.median(),
        "log_pop_density": data.log_pop_density.median(),
    })
    zz = model.predict(grid).reshape(xx.shape)
    # Do not display a smooth prediction in NDVI/impervious combinations that
    # have almost no observed grids. Random forests can otherwise look more
    # certain than the data warrant in rare combinations.
    pair = data[["ndvi", "impervious_surface_ratio"]].to_numpy()
    scale = pair.std(axis=0)
    neighbour = NearestNeighbors(n_neighbors=2).fit(pair / scale)
    observed_spacing = neighbour.kneighbors(pair / scale)[0][:, 1]
    distance = NearestNeighbors(n_neighbors=1).fit(pair / scale).kneighbors(
        grid[["ndvi", "impervious_surface_ratio"]].to_numpy() / scale
    )[0][:, 0]
    supported = distance <= np.quantile(observed_spacing, .98)
    zz = np.ma.masked_where(~supported.reshape(xx.shape), zz)

    fig, ax = plt.subplots(figsize=(8.8, 6.6), dpi=220)
    cmap = plt.get_cmap("YlOrRd").copy(); cmap.set_bad("#eeeeee")
    mesh = ax.contourf(xx, yy, zz, levels=18, cmap=cmap)
    contour = ax.contour(xx, yy, zz, levels=8, colors="#5b1a1a", linewidths=.55, alpha=.65)
    ax.clabel(contour, inline=True, fontsize=8, fmt="%.1f℃")
    cb = fig.colorbar(mesh, ax=ax, pad=.02)
    cb.set_label("随机森林预测 LST（℃）")
    ax.set(
        xlabel="NDVI（从低植被到高植被）", ylabel="不透水面比例",
        title="植被与硬化地表的组合关系：2023-06-02 单景\n海拔和人口密度固定在样本中位数（灰色＝样本稀少）",
    )
    fig.text(.5, .01, "探索性模型响应面；反映条件关联，不代表“增加植被会导致降温”。", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(OUT / "figure_01_ndvi_impervious_response_surface.png", bbox_inches="tight")
    plt.close(fig)

    # A transparent observed-data companion: medians in cells with enough grids.
    data["ndvi_bin"] = pd.qcut(data.ndvi, 5, duplicates="drop")
    data["impervious_bin"] = pd.qcut(data.impervious_surface_ratio, 5, duplicates="drop")
    observed = data.pivot_table(index="impervious_bin", columns="ndvi_bin", values="observed_LST", aggfunc="median", observed=True)
    count = data.pivot_table(index="impervious_bin", columns="ndvi_bin", values="observed_LST", aggfunc="size", observed=True)
    labels_x = [f"{interval.left:.2f}–{interval.right:.2f}" for interval in observed.columns]
    labels_y = [f"{interval.left:.2f}–{interval.right:.2f}" for interval in observed.index]
    fig, ax = plt.subplots(figsize=(8.8, 6.6), dpi=220)
    image = ax.imshow(observed, cmap="YlOrRd", aspect="auto")
    for r in range(observed.shape[0]):
        for c in range(observed.shape[1]):
            value, n = observed.iloc[r, c], count.iloc[r, c]
            if pd.notna(value):
                ax.text(c, r, f"{value:.1f}℃\nn={int(n)}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, pad=.02, label="网格 LST 中位数（℃）")
    ax.set_xticks(range(len(labels_x)), labels_x, rotation=25, ha="right")
    ax.set_yticks(range(len(labels_y)), labels_y)
    ax.set(xlabel="NDVI 五分位区间", ylabel="不透水面比例五分位区间", title="真实观测分组：不同植被—硬化组合的 LST 中位数\n2023-06-02 单景，500m 网格")
    fig.tight_layout()
    fig.savefig(OUT / "figure_02_observed_ndvi_impervious_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    surface = pd.DataFrame({"ndvi": xx.ravel(), "impervious_surface_ratio": yy.ravel(), "predicted_lst_c": zz.filled(np.nan).ravel(), "supported_by_nearby_observation": supported})
    surface.to_csv(OUT / "ndvi_impervious_response_surface.csv", index=False, encoding="utf-8-sig")
    observed.to_csv(OUT / "observed_lst_median_by_ndvi_impervious_quintile.csv", encoding="utf-8-sig")
    summary = [
        "# 单景组合效应图说明",
        "",
        "- 数据：深圳市 2023-06-02 Landsat 8 单景、500m网格。",
        f"- 有效模型样本：{len(data):,} 个网格。",
        "- 图1为随机森林在海拔、人口密度固定在样本中位数时的预测响应面。",
        "- 图2为真实观测的五分位分组中位数，不控制其他变量。",
        "- 两图均用于提出“组合关系/阈值”假设，不支持因果表述。",
        "- 跨日期稳定性和持续热点结论需要第二、第三景成功提取后再计算。",
    ]
    (OUT / "README.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()


