"""
generate_notebook.py
--------------------------------------------------------------------------------
生成同步版交互式检查 Notebook: notebooks/task_a_data_preprocessing.ipynb (v4.0 真实数据版)
--------------------------------------------------------------------------------
"""

import os
import nbformat as nbf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_NB_PATH = os.path.join(PROJECT_ROOT, "notebooks", "task_a_data_preprocessing.ipynb")


def main() -> None:
    nb = nbf.v4.new_notebook()

    nb.cells.append(
        nbf.v4.new_markdown_cell(
            """# 《深圳市城市绿地、地表温度与人口热暴露探索性空间分析（真实数据重建版 v4.0）》
## 任务 A：真实多源空间数据获取、严格 500m UTM 网格构建与 QA 质量核查

**核心数据源（全部来自公开权威遥感与地理空间平台，无模拟公式生成）：**
1. **市界与区界**：阿里云 DataV GeoAtlas 深圳市标准行政区划（`adcode 440300`，覆盖全部 9 个区级政区），于 `EPSG:32649` 构建严格 **500m × 500m** 方格并按真实市界裁剪（9,034 个网格：8,097 个完整 0.25 km² 格 + 937 个边缘裁剪格）；
2. **地表温度与植被指数**：USGS Landsat 8 Collection 2 Level-2 真实场景 `LC08_L2SP_122044_20230602_02_T1`（2023-06-02），严格读取官方 `MTL.txt` 缩放系数并按 `QA_PIXEL` 位掩膜剔除云/云影/卷云/填补/雪像元（有效像元占比 >= 50%，产出 7,136 个有效观测格 `observed_LST` 与 1,898 个自然缺失格）；
3. **土地覆被**：ESA WorldCover 10m 2021 v200（真实像元计数聚合，以实际有效像元 `wc_valid_pixels` 为分母）；
4. **数字高程**：NASA NASADEM 30m（SRTM 再处理全球高程产品）；
5. **人口分布**：Kontur Population China 400m H3 六边形人口数据（2023-11-01），面积加权求和后除以真实网格面积。
"""
        )
    )

    nb.cells.append(
        nbf.v4.new_code_cell(
            """import json
import numpy as np
import pandas as pd
import geopandas as gpd

print("依赖加载成功！")"""
        )
    )

    nb.cells.append(nbf.v4.new_markdown_cell("## 1. 检查数据源追踪清单与 Landsat 中间 QA 统计"))
    nb.cells.append(
        nbf.v4.new_code_cell(
            """with open('../data/raw/data_source_manifest.json', 'r', encoding='utf-8') as f:
    manifest = json.load(f)

print("主场景 ID:", manifest['data_sources']['landsat_c2_l2']['scene_id'])
print("采集时间 UTC:", manifest['data_sources']['landsat_c2_l2']['acquisition_datetime_utc'])

df_ls = pd.read_csv('../data/intermediate/landsat_grid_stats.csv')
print("\\n真实缺失原因统计:")
print(df_ls['lst_missing_reason'].value_counts())
df_ls.head()"""
        )
    )

    nb.cells.append(nbf.v4.new_markdown_cell("## 2. 检查最终主表（区分 `observed_LST`、`is_naturally_missing` 与 `LST_imputed`）"))
    nb.cells.append(
        nbf.v4.new_code_cell(
            """df = pd.read_csv('../data/processed/shenzhen_heat_equity_grid.csv')
print("总网格数:", len(df), "| 列数:", df.shape[1])
print("真实有效 observed_LST 网格数:", (df['is_naturally_missing'] == 0).sum())
print("自然缺失网格数:", (df['is_naturally_missing'] == 1).sum())
print("景内云缺失制图填充数:", (df['is_cartographic_imputed'] == 1).sum())

assert 'LST_celsius_true' not in df.columns
assert 'is_urban_village' not in df.columns
df[['grid_id', 'district', 'is_edge_cell', 'grid_area_km2', 'observed_LST', 'ndvi', 'vegetation_fraction', 'elevation_m', 'pop_density_per_km2', 'lst_missing_reason']].head(10)"""
        )
    )

    nb.cells.append(nbf.v4.new_markdown_cell("## 3. 晴空受控遮蔽插补对比表与合规空间 5 折交叉验证基线"))
    nb.cells.append(
        nbf.v4.new_code_cell(
            """comp_df = pd.read_csv('../data/processed/missing_value_imputation_comparison.csv')
display(comp_df)

cv_df = pd.read_csv('../data/processed/primary_sample_spatial_cv_baseline.csv')
cv_df[cv_df['fold'] == 'pooled_oof']"""
        )
    )

    nb.cells.append(nbf.v4.new_markdown_cell("## 4. 真实数据各行政区与下垫面探索性统计（仅 `is_naturally_missing == 0` 主样本）"))
    nb.cells.append(
        nbf.v4.new_code_cell(
            """obs = df[df['is_naturally_missing'] == 0].copy()
display(obs.groupby('land_cover_type')['observed_LST'].agg(['count', 'mean', 'median', 'std']).round(2))
pd.read_csv('../data/processed/shenzhen_districts_summary.csv')"""
        )
    )

    nb.cells.append(nbf.v4.new_markdown_cell("## 5. 真实数据 4 合 1 探索性空间分析看板"))
    nb.cells.append(
        nbf.v4.new_code_cell(
            """from IPython.display import Image
Image('../data/processed/eda_preview_shenzhen_uhi.png')"""
        )
    )

    nb.metadata["language_info"] = {"name": "python"}
    os.makedirs(os.path.dirname(OUTPUT_NB_PATH), exist_ok=True)
    with open(OUTPUT_NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook 生成成功: {OUTPUT_NB_PATH}")


if __name__ == "__main__":
    main()
