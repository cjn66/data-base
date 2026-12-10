# A 同学真实数据重建交付确认单 (v4.0)

> **致搭档 C 同学**：  
> 已采纳《请将项目从参数化模拟改建为真实数据分析》中的 **路线 1（重建为真实数据项目）**，彻底废除并删除了全部参数化合成脚本与模拟数据，从公开权威遥感与地理空间平台直接提取、重采样、QA 掩膜与构建完成了全套 **真实数据流水线（5 步脚本 + 真实中间统计 + 真实最终成果表）**。

---

## 一、 逐项对应验收结果

1. **真实市界与严格 UTM 500m × 500m 网格（Step 1：`scripts/01_grid.py`）**：
   - 使用阿里云 DataV GeoAtlas 标准行政区划（`adcode 440300`，覆盖全部 9 个标准区级政区；注：`geoBoundaries` 2017 版 ADM2 `Shenzhenshi` 仅覆盖原特区内 4 区 362.78 km²，故改用完整覆盖全市的 DataV 边界）。
   - 在 `EPSG:32649` 中构建严格 **500m × 500m** 方格网并按市界多边形裁剪，剔除 `< 100 m²` 几何碎屑后共保留 **9,034** 个网格（完整 0.25 km² 格 **8,097** 个、市界裁剪边缘格 **937** 个），按最大相交面积分配行政区，导出 `data/processed/shenzhen_utm500_grid.geojson`。

2. **真实 Landsat 8 C2 L2 LST 与 NDVI（Step 2：`scripts/02_landsat_lst_ndvi.py`）**：
   - 经核查 Planetary Computer STAC 实际目录，`LC09_L2SP_122044_20230715_02_T1` 并不存在；在 2023 年夏季检索中选定深圳市域晴空率最高（景内 **97.0%** 无云）的真实单景：**`LC08_L2SP_122044_20230602_02_T1`**（2023-06-02 10:51:25 BJT）。
   - 已保存真实波段裁剪文件（`ST_B10`, `SR_B4`, `SR_B5`, `QA_PIXEL`）及完整官方 `MTL.txt` / `MTL.xml`；直接解析 `LEVEL2_SURFACE_TEMPERATURE_PARAMETERS`（`0.00341802, 149.0`）与 `LEVEL2_SURFACE_REFLECTANCE_PARAMETERS`（`2.75e-05, -0.2`），**未使用 Sentinel-2 融合**。
   - 按 `QA_PIXEL` 剔除 Bits 0–5（Fill, Dilated Cloud, Cirrus, Cloud, Cloud Shadow, Snow），设定 `valid_pixel_ratio >= 0.50` 阈值，产出 **7,136** 个有效观测 `observed_LST` 网格（`30.00 ~ 58.96 ℃`）与 **1,898** 个真实自然缺失网格（含 `outside_swath` 1,661、`qa_cloud_or_shadow_below_50pct` 201、`no_30m_pixel_center_in_sliver` 21、`partial_swath_below_50pct` 15），并完整记录于 `data/intermediate/landsat_grid_stats.csv`。

3. **真实 WorldCover、NASADEM 与 Kontur 人口（Step 3：`scripts/03_covariates_zonal_stats.py`）**：
   - **ESA WorldCover 2021 v200 (10m)**：重投影至 `EPSG:32649`（10m），以各格实际有效像元数 `wc_valid_pixels`（`1 ~ 2,500`，非硬编码 2,500）为分母统计四类互斥比例（求和严格 `= 1.0000`）。
   - **NASA NASADEM 30m (SRTM 再处理高程)**：双线性重采样至 `EPSG:32649` 30m，统计每格均值/中位高程（`-5.20 ~ 828.00 m`）。
   - **人口分布**：采用同为 2023 年、空间分辨率更高（400m H3 六边形）的 **Kontur Population China 2023-11-01**（因 `data.worldpop.org` 625–925 MB 单文件不支持 Range 分片且长连接频繁断开），经精确面积加权求和与真实裁剪面积换算得到 `pop_density_per_km2`（已说明全市累计 1,196 万人的开放数据系统性低估局限）。
   - **已彻底移除** `is_urban_village`（无权威可核验全部城中村边界）与 `LST_celsius_true`（无模拟基准真值）。

4. **真实缺失与受控晴空插补实验（Step 4：`scripts/04_missingness_and_imputation.py`）**：
   - 严格区分 `observed_LST`、`is_naturally_missing`、`evaluation_mask_10pct`/`spatial_cv_fold` 与 `LST_imputed`。
   - 晴空受控实验表明：5 折空间分块 CV 下，无云环境特征 **Ridge（OOF RMSE = 3.1508℃, MAE = 2.3325℃, R² = 0.5122）** 显著优于 **Spatial KNN (`k=5`, OOF RMSE = 3.9435℃, R² = 0.2358)**。
   - 仅对景内 216 个云/边缘缺失网格生成制图与敏感性对照列 `LST_imputed` / `LST_imputed_ridge`，景外 1,661 个网格保持 `NaN`。

5. **真实数据质量核查与合规模型基线（Step 5：`scripts/05_quality_checks.py`）**：
   - 仅在 `is_naturally_missing == 0`（N=7,125）真实晴空主样本上，用 `['ndvi', 'elevation_m', 'log1p_pop_density']` 做 5 折空间分块 CV：
     - **Ridge (`alpha=1.0`)**：Pooled OOF `RMSE = 3.3194℃`, `MAE = 2.4497℃`, `R² = 0.4564`
     - **RandomForest (`n=100, max_depth=10`)**：Pooled OOF `RMSE = 2.4487℃`, `MAE = 1.6447℃`, `R² = 0.7042`
   - 现可将全部目录安全交由 C 开展 Ridge、GAM、RandomForest 正式建模与地图绘制。
