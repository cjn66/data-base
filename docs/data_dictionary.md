# 数据字典与字段规范 (Data Dictionary v4.0 — 真实数据重建版)

**编制角色**：同学 A（数据获取、真实栅格提取与空间预处理）  
**版本**：v4.0（2026-11-30，全面重构为 100% 真实公开遥感与地理空间数据）  
**研究定位**：深圳 2023-06-02 单景（`LC08_L2SP_122044_20230602_02_T1`）、严格 UTM `500m × 500m` 网格（`EPSG:32649`）探索性空间分析

---

## 一、 交付数据文件清单

| 文件路径 | 格式 | 维度 | 说明 |
| :--- | :--- | :---: | :--- |
| `data/intermediate/sz_utm500_grid.gpkg` | GeoPackage (`EPSG:32649`) | 9,034 格 | 严格 500m×500m 方格网（完整格 8,097 + 边缘裁剪格 937） |
| `data/intermediate/landsat_grid_stats.csv` | CSV | 9,034 × 15 | 逐格 Landsat 8 30m 像元总数、景内像元、QA 有效像元、`observed_LST`、`ndvi` 与缺失原因 |
| `data/intermediate/covariates_grid_stats.csv` | CSV | 9,034 × 16 | WorldCover 10m 像元计数、NASADEM 30m 高程统计、Kontur 400m 人口加权统计 |
| `data/processed/shenzhen_utm500_grid.geojson` | GeoJSON (`OGC:CRS84`) | 9,034 格 | Step 1 纯格网几何文件 |
| `data/processed/shenzhen_heat_equity_grid.csv` | CSV | 9,034 × 46 | **最终主数据集**（正式模型仅使用 `is_naturally_missing == 0` 的 7,136 格，或 NDVI 有效 7,125 格） |
| `data/processed/shenzhen_heat_equity_grid.geojson` | GeoJSON (`OGC:CRS84`) | 9,034 格 | 与主 CSV 属性完全一致的 GIS 多边形图层 |
| `data/processed/shenzhen_districts_summary.csv` | CSV | 9 × 15 | 深圳市 9 个标准区级政区汇总对比表 |
| `data/processed/missingness_inventory.csv` | CSV | 1,898 × 11 | 全部自然缺失网格（`is_naturally_missing == 1`）及逐格 QA 像元与原因清单 |
| `data/processed/missing_value_imputation_comparison.csv` | CSV | 3 × 9 | 晴空受控遮蔽实验中 3 种插补方法的对比汇总 |
| `data/processed/imputation_split_details.csv` | CSV | 21 × 7 | 每方法在 10% 随机留出及 5 折空间分块 CV 各折详细指标 |
| `data/processed/knn_k_sensitivity.csv` | CSV | 5 × 8 | 标准化 Spatial KNN 在 `k ∈ {3, 5, 7, 10, 15}` 下的敏感性对比 |
| `data/processed/evaluation_mask_manifest.csv` | CSV | 9,034 × 6 | 区分自然缺失 `is_naturally_missing` 与人为评估遮蔽 `evaluation_mask_10pct` / `spatial_cv_fold` |
| `data/processed/primary_sample_spatial_cv_baseline.csv` | CSV | 12 × 7 | 真实主样本 5 折空间分块 CV 基线结果（Ridge vs RandomForest） |

---

## 二、 主表 46 个字段详细定义与模型使用规则

| 序号 | 字段名 | 中文释义 | 类型 | 实测范围 / 取值 | 数据来源与计算规则 | 模型权限 |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| 1 | `city` | 城市名称 | str | `深圳市` | 固定标识 | 仅标识 |
| 2 | `acquisition_date` | 卫星采集日期 | str | `2023-06-02` | Landsat-8 真实过境日（UTC 02:51:25） | 仅标识 |
| 3 | `source_scene_id` | Landsat 场景 ID | str | `LC08_L2SP_122044_20230602_02_T1` | USGS Collection 2 Level-2 真实景号 | 仅标识 |
| 4 | `crs` | 坐标参考系 | str | `EPSG:32649 (analysis) / OGC:CRS84 (GeoJSON)` | 分析与导出双参考系说明 | 仅标识 |
| 5 | `grid_id` | 网格主键 | str | `SZ_UTM500_xxx_yyy` | 按 UTM 500m 行列索引稳定编码（9,034 唯一） | 主键索引 |
| 6 | `cell_col` | UTM 列索引 | int | `0 ~ 180` | `EPSG:32649` 500m 网格列号 | 空间索引 |
| 7 | `cell_row` | UTM 行索引 | int | `0 ~ 103` | `EPSG:32649` 500m 网格行号 | 空间索引 |
| 8 | `district` | 所属行政区 | str | 深圳 9 个标准行政区 | DataV `440300` 按最大相交面积分配（大鹏归属龙岗区 440307） | 分组汇总 |
| 9 | `adcode` | 行政区划代码 | str | `440303` ~ `440311` | 国家标准行政区划代码 | 分组标识 |
| 10 | `is_edge_cell` | 是否边界裁剪格 | int | `0`（8,097 格）/ `1`（937 格） | `0` 为完整 500m×500m，`1` 为被市界裁剪的边缘格 | 质量标记 |
| 11 | `grid_area_m2` | 真实网格面积 (m²) | float | `122.4` ~ `250,000.0` (m²) | `EPSG:32649` 下裁剪后多边形真实面积 | 面积基准 |
| 12 | `grid_area_km2` | 真实网格面积 (km²) | float | `0.000122` ~ `0.250000` (km²) | `grid_area_m2 / 1e6` | 密度换算基准 |
| 13 | `utm_x_m` | 质心东向坐标 | float | `782,913` ~ `873,174` (m) | `EPSG:32649` 质心 X | **禁止入模**（仅空间块划分/制图 KNN） |
| 14 | `utm_y_m` | 质心北向坐标 | float | `2,479,745` ~ `2,530,899` (m) | `EPSG:32649` 质心 Y | **禁止入模**（仅空间块划分/制图 KNN） |
| 15 | `longitude` | 质心经度 | float | `113.7524` ~ `114.6272` (°) | `EPSG:4326` 质心经度 | **禁止入模**（仅制图） |
| 16 | `latitude` | 质心纬度 | float | `22.3987` ~ `22.8602` (°) | `EPSG:4326` 质心纬度 | **禁止入模**（仅制图） |
| 17 | `land_cover_type` | 主导下垫面分类 | str | 5 类（绿地/水体/建设/裸地/混合） | 由真实 WorldCover 四比例按规则归类 | 分组探索 |
| 18 | `wc_valid_pixels` | WorldCover 有效像元数 | int | `1` ~ `2,500` | 格内真实 10m 有效像元计数（**非硬编码 2,500**） | 质检追溯 |
| 19 | `vegetation_fraction` | 植被覆盖比例 | float | `0.0000` ~ `1.0000` | WorldCover `{10,20,30,40} / wc_valid_pixels` | **禁止与其余互补覆被比例同时入模** |
| 20 | `impervious_surface_ratio` | 不透水硬化面比例 | float | `0.0000` ~ `1.0000` | WorldCover `{50} / wc_valid_pixels` | **禁止与其余互补覆被比例同时入模** |
| 21 | `water_ratio` | 水体湿地比例 | float | `0.0000` ~ `1.0000` | WorldCover `{80,90,95} / wc_valid_pixels` | **禁止与其余互补覆被比例同时入模** |
| 22 | `bare_soil_ratio` | 裸地稀疏植被比例 | float | `0.0000` ~ `1.0000` | `1 - (veg + imp + water)`，四类和严格 `= 1.0000` | **禁止与其余互补覆被比例同时入模** |
| 23 | `dem_valid_pixels` | DEM 有效像元数 | int | `1` ~ `285` | 格内 NASADEM 30m 有效像元数 | 质检追溯 |
| 24 | `elevation_m` | 网格平均高程 | float | `-5.20` ~ `828.00` (m) | NASADEM 30m 重投影均值 | **允许特征** |
| 25 | `elevation_median_m` | 网格中位高程 | float | `-5.00` ~ `836.00` (m) | NASADEM 30m 重投影中位数 | 稳健对照 |
| 26 | `grid_population` | 网格估算常住人口 | float | `0.00` ~ `11,534.54` (人) | Kontur 400m 六边形精确面积加权求和（全市共 11,961,745 人） | 汇总统计 |
| 27 | `pop_density_per_km2` | 人口密度 | float | `0.00` ~ `46,138.16` (人/km²) | `grid_population / grid_area_km2` | **允许以 `log1p(...)` 入模**（禁止解释 `heat_exposure_index`） |
| 28 | `total_landsat_pixels` | 格内 Landsat 总像元数 | int | `0` ~ `289` | 30m 像元中心落入网格数量 | 质检追溯 |
| 29 | `in_swath_pixels` | 景内像元数 | int | `0` ~ `289` | `QA_PIXEL Bit 0 == 0` 像元数 | 质检追溯 |
| 30 | `valid_lst_pixels` | LST 有效像元数 | int | `0` ~ `289` | `QA_PIXEL` 无云/阴影/卷云/填补/雪且 `ST_B10 > 0` | 质检追溯 |
| 31 | `valid_lst_ratio` | LST 有效像元占比 | float | `0.0000` ~ `1.0000` | `valid_lst_pixels / total_landsat_pixels` | 阈值过滤 (`>= 0.50`) |
| 32 | `valid_ndvi_pixels` | NDVI 有效像元数 | int | `0` ~ `289` | `QA_PIXEL` 晴空且 `0 <= SR <= 1` 像元数 | 质检追溯 |
| 33 | `valid_ndvi_ratio` | NDVI 有效像元占比 | float | `0.0000` ~ `1.0000` | `valid_ndvi_pixels / total_landsat_pixels` | 阈值过滤 (`>= 0.50`) |
| 34 | `ndvi` | Landsat-8 SR NDVI | float | `-0.9572` ~ `0.8703`（含缺失 `NaN`） | 有效 30m 像元 `(SR_B5 - SR_B4)/(SR_B5 + SR_B4)` 均值 | **允许特征** |
| 35 | `observed_LST` | **真实观测地表温度** | float | `30.00` ~ `58.96` (℃)，7,136 非空 / 1,898 `NaN` | `valid_lst_ratio >= 0.50` 时取有效像元中位数 | **正式模型唯一因变量**（仅 `is_naturally_missing == 0`） |
| 36 | `lst_mean_c` | 格内 LST 均值 | float | `30.00` ~ `58.97` (℃) | 有效像元算术均值 | 仅敏感性对照 |
| 37 | `lst_std_c` | 格内 LST 标准差 | float | `0.00` ~ `9.38` (℃) | 有效像元标准差 | 格内异质性参考 |
| 38 | `is_naturally_missing` | 自然缺失标志 | int | `0`（7,136）/ `1`（1,898） | `1` 表示因 `QA_PIXEL` 云掩膜或位于景外而自然缺失 | **主样本筛选器 (`== 0`)** |
| 39 | `lst_missing_reason` | 精确缺失原因 | str | `none` / `outside_swath` / `qa_cloud_or_shadow_below_50pct` / `partial_swath_below_50pct` / `no_30m_pixel_center_in_sliver` | 逐格可追溯缺失原因分类 | 缺失审计 |
| 40 | `LST_imputed` | 景内制图填补 LST | float | 7,352 非空 / 1,682 `NaN` | 仅对景内云/边缘缺失 216 格填标准化 Spatial KNN (`k=5`)；景外不外推 | **仅制图与敏感性对照；严禁入主模型** |
| 41 | `LST_imputed_ridge` | 景内 Ridge 填补对照 | float | 7,352 非空 / 1,682 `NaN` | 仅对景内缺失 216 格填 Ridge 预测值（空间 CV 误差优于 KNN） | **仅稳健性对照；严禁入主模型** |
| 42 | `is_cartographic_imputed` | 景内制图插补标记 | int | `0` / `1`（共 216 个） | `1` 表示该格由 `LST_imputed` 填充了景内缺失 | 制图符号区分 |
| 43 | `district_green_baseline_lst` | 区级高植被基准温度 | float | `35.60` ~ `39.40` (℃) | 仅由各区 `is_naturally_missing==0` 且 `vegetation_fraction >= 0.60` 的网格求 `observed_LST` 均值 | **禁止作 LST 预测特征** |
| 44 | `cooling_deficit_lst` | 相对高植被基准温差 | float | `-8.85` ~ `+21.01` (℃)（缺失行保持 `NaN`） | `observed_LST - district_green_baseline_lst` | **禁止作 LST 预测特征** |
| 45 | `heat_exposure_index` | 人口热暴露综合指数 | float | `0.00` ~ `1081.59` [℃·(10³人/km²)] | `max(0, observed_LST - 35.0) * (pop_density_per_km2 / 1000)`（35.0℃ 为操作阈值，缺失行为 `NaN`） | **禁止以人口密度解释该指标；禁止作 LST 特征** |
| 46 | `vulnerability_category` | 探索性双变量分位分组 | str | 4 类 + `无有效LST观测` | 按主样本 70 分位 `temp_p70=44.57℃` 与 `pop_p70=7685.00 人/km²` 划分 | **禁止作 LST 预测特征** |
