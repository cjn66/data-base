# 数据处理流水线执行日志 (Processing Log v4.0 — 真实数据重建版)

**流水线版本**：v4.0-real-data  
**执行时间**：2026-11-30  
**运行环境**：Python 3.12.10 (Windows), `rasterio 1.5.2`, `geopandas`, `shapely`, `pyproj`, `scikit-learn`  

---

## 一、 5 步真实数据流水线实测记录

### Step 1 (`scripts/01_grid.py`)：真实市界与严格 500m × 500m UTM 格网
* **输入**：`data/raw/boundaries/shenzhen_440300_datav.geojson`（DataV `440300`, 9 区）
* **处理**：转换至 `EPSG:32649`，构建 500m × 500m 规则方格网并按市界多边形裁剪，剔除 `< 100 m²` 几何碎屑；按最大相交面积分配行政区。
* **输出**：`data/intermediate/sz_utm500_grid.gpkg`、`data/processed/shenzhen_utm500_grid.geojson`
* **实测指标**：有效网格 **9,034** 个（完整 0.25 km² 格 **8,097** 个，边界裁剪边缘格 **937** 个，边缘格面积 `0.000122 ~ 0.249998 km²`，总覆盖面积 `2,139.16 km²`）。

### Step 2 (`scripts/02_landsat_lst_ndvi.py`)：真实 Landsat-8 LST 与 NDVI 提取
* **输入**：`LC08_L2SP_122044_20230602_02_T1`（`ST_B10`, `SR_B4`, `SR_B5`, `QA_PIXEL`, `MTL.txt`）
* **处理**：读取 `LEVEL2_SURFACE_TEMPERATURE_PARAMETERS`（`0.00341802, 149.0`）与 `LEVEL2_SURFACE_REFLECTANCE_PARAMETERS`（`2.75e-05, -0.2`）；按 `QA_PIXEL` 剔除 Bits 0–5；要求网格内有效像元比例 `>= 0.50`；LST 取中位数，NDVI 取均值。
* **输出**：`data/intermediate/landsat_grid_stats.csv`
* **实测指标**：
  - 有效观测 `observed_LST`：**7,136** 格（`78.99%`），范围 **`30.00 ~ 58.96 ℃`**（均值 `41.56 ℃`，中位数 `42.35 ℃`）
  - 有效 `ndvi`：**7,125** 格（另有 11 个纯水体格反射率负值置 `NaN`），范围 **`-0.9572 ~ 0.8703`**（均值 `0.4561`）
  - 自然缺失（**1,898** 格）：`outside_swath = 1,661`、`qa_cloud_or_shadow_below_50pct = 201`、`no_30m_pixel_center_in_sliver = 21`、`partial_swath_below_50pct = 15`

### Step 3 (`scripts/03_covariates_zonal_stats.py`)：真实 WorldCover、NASADEM 与 Kontur 协变量提取
* **输入**：
  - ESA WorldCover 2021 v200（`N21E111`, `N21E114` -> 重投影 `EPSG:32649` 10m 最近邻）
  - NASA NASADEM 30m（`n22e113`, `n22e114` -> 重投影 `EPSG:32649` 30m 双线性）
  - Kontur Population China 2023-11-01（400m H3 六边形裁剪至深圳 -> `EPSG:32649` 面积加权）
* **输出**：`data/intermediate/covariates_grid_stats.csv`
* **实测指标**：
  - WorldCover 有效像元 `wc_valid_pixels`：`1 ~ 2,500`，全表植被均值 `0.511`、硬化均值 `0.318`
  - NASADEM 平均高程范围：`-5.20 ~ 828.00 m`（均值 `73.94 m`）
  - Kontur 人口汇总：**11,961,745 人**，人口密度均值 `5,355.50 人/km²`（最高 `46,138.16 人/km²`）

### Step 4 (`scripts/04_missingness_and_imputation.py`)：真实缺失清单、晴空受控插补实验与主表导出
* **受控评估实验**（仅在 `is_naturally_missing == 0`, N=7,136 真实晴空观测上用无云协变量评估）：

| 算法 | 10% 随机留出 (N=713) RMSE / MAE / R² | 5 折空间分块 CV Pooled OOF (N=7,136) RMSE / MAE / R² | 说明 |
| :--- | :---: | :---: | :--- |
| District Mean | `4.2896 / 3.6040 / 0.0955` | `4.8228 / 4.1174 / -0.1430` | 区均值基线 |
| Ridge (`veg + elev + log_pop`) | `2.9424 / 2.1888 / 0.5744` | **`3.1508 / 2.3325 / 0.5122`** | **空间分块泛化最优** |
| Spatial KNN (`k=5`, 标准化) | `1.8379 / 1.2127 / 0.8340` | `3.9435 / 2.4401 / 0.2358` | 仅邻近随机掩膜低，大块空间外推劣于 Ridge |

* **景内制图填补**：仅对景内云/部分条带缺失 **216** 格生成 `LST_imputed` 与 `LST_imputed_ridge`；景外 `1,661` 格与碎屑 `21` 格保持 `NaN`。
* **输出**：`shenzhen_heat_equity_grid.csv`（9,034 × 46）、`shenzhen_heat_equity_grid.geojson`、`shenzhen_districts_summary.csv`、`missingness_inventory.csv`、`missing_value_imputation_comparison.csv`、`imputation_split_details.csv`、`knn_k_sensitivity.csv`、`evaluation_mask_manifest.csv`。

### Step 5 (`scripts/05_quality_checks.py`)：质量审计与合规空间 CV 基线
* **全部 5 项硬断言通过**（UTM 500m 面积、真实 WorldCover 分母及和为 1、人口密度自洽、缺失清单与隔离、GeoJSON 与 CSV 一致）。
* **合规基线建模**（`is_naturally_missing == 0`, N=7,125，因变量 `observed_LST`，特征 `['ndvi', 'elevation_m', 'log1p_pop_density']`，5 折空间分块 CV）：
  - `Ridge (alpha=1.0)`：Pooled OOF `RMSE = 3.3194℃`, `MAE = 2.4497℃`, `R² = 0.4564`
  - `RandomForest (n=100, max_depth=10)`：Pooled OOF `RMSE = 2.4487℃`, `MAE = 1.6447℃`, `R² = 0.7042`
* **EDA 看板**：输出基于真实观测数据的 `data/processed/eda_preview_shenzhen_uhi.png`。

---

## 二、 一键复现命令

```powershell
python scripts/01_grid.py
python scripts/02_landsat_lst_ndvi.py
python scripts/03_covariates_zonal_stats.py
python scripts/04_missingness_and_imputation.py
python scripts/05_quality_checks.py
```
