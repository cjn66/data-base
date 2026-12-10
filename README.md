# 《深圳市城市绿地、地表温度与人口热暴露探索性空间分析（真实数据重建版 v4.0）》

本仓库为 **同学 A** 完成的 **100% 真实开放遥感与地理空间数据重建版** 交付成果。已彻底移除早期参数化模拟脚本与合成数据，全流程直接从公开卫星影像、土地覆被、高程、人口与行政边界提取并验证。

---

## 一、 真实数据源与核心指标摘要

| 模块 | 真实来源与版本 | 核心规格与实测产出 |
| :--- | :--- | :--- |
| **研究边界与网格** | 阿里云 DataV GeoAtlas `440300`（9 个标准区级政区） | 在 `EPSG:32649` 构建严格 **500m × 500m** 方格网并按真实市界裁剪：共 **9,034** 格（完整 0.25 km² 格 **8,097** + 边缘裁剪格 **937**） |
| **LST 与 NDVI** | USGS Landsat 8 C2 L2 `LC08_L2SP_122044_20230602_02_T1`（2023-06-02） | 按 `MTL.txt` 官方参数与 `QA_PIXEL`（剔除 Bits 0–5，有效占比 `>=50%`）提取：有效 `observed_LST` **7,136** 格（`30.00 ~ 58.96 ℃`，均值 `41.56 ℃`），自然缺失 **1,898** 格（景外 `1,661`、云/云影 `201` 等）；未使用 Sentinel-2 融合 |
| **土地覆被** | ESA WorldCover 10m 2021 v200 (`N21E111`, `N21E114`) | 按真实有效 10m 像元数 `wc_valid_pixels`（`1~2,500`）统计四类互斥比例（均值：植被 `0.511`、不透水面 `0.318`） |
| **数字高程** | NASA NASADEM 30m (`n22e113`, `n22e114`) | 双线性重采样至 `EPSG:32649` 30m，格内均值范围 `-5.20 ~ 828.00 m` |
| **人口分布** | Kontur Population China 2023-11-01 (400m H3) | 精确多边形相交面积加权求和除以真实网格面积（全市累计 1,196 万人，密度均值 `5,355.5 人/km²`） |
| **合规基线 CV** | 仅主样本 (`is_naturally_missing==0`, N=7,125)，5 折空间分块 CV | 特征 `['ndvi', 'elevation_m', 'log1p_pop_density']`：Ridge `R²=0.4564` (`RMSE=3.3194℃`)，RandomForest `R²=0.7042` (`RMSE=2.4487℃`) |

---

## 二、 目录结构

```text
├── data/
│   ├── raw/                              # 真实裁剪输入副本、官方 MTL、校验值清单 (data_source_manifest.json)
│   ├── intermediate/                     # Step 1-3 中间产物（格网 GPKG、Landsat QA 像元计数表、协变量表）
│   └── processed/                        # 最终交付 CSV、GeoJSON、缺失清单、插补对比表、EDA 看板图
├── scripts/
│   ├── 01_grid.py                        # Step 1：真实边界与严格 500m×500m UTM 格网构建
│   ├── 02_landsat_lst_ndvi.py            # Step 2：真实 Landsat-8 ST_B10/SR_B4/SR_B5/QA_PIXEL 提取
│   ├── 03_covariates_zonal_stats.py      # Step 3：WorldCover 10m、NASADEM 30m、Kontur 400m 分区统计
│   ├── 04_missingness_and_imputation.py  # Step 4：自然缺失清单、晴空受控插补实验与最终表导出
│   ├── 05_quality_checks.py              # Step 5：质量断言、5 折空间分块 CV 基线与真实 EDA 出图
│   └── generate_notebook.py              # 生成同步检查 Notebook
├── notebooks/
│   └── task_a_data_preprocessing.ipynb   # 交互式核查 Notebook
├── docs/
│   ├── metadata.md                       # 元数据与数据源技术口径
│   ├── processing_log.md                 # 5 步真实流水线执行日志与实测指标
│   ├── data_dictionary.md                # 46 个字段精确定义与模型使用规则
│   ├── A_CONFIRMATION_RESPONSE.md        # 致 C 同学真实数据重建交付确认单
│   ├── DEFENSE_SURVIVAL_GUIDE_A.md       # 答辩合规速查卡
│   └── KAGGLE_AND_OPEN_SOURCES.md        # 公开数据源链接索引
├── requirements.txt
└── README.md
```

---

## 三、 环境安装与一键复现

```powershell
pip install -r requirements.txt

python scripts/01_grid.py
python scripts/02_landsat_lst_ndvi.py
python scripts/03_covariates_zonal_stats.py
python scripts/04_missingness_and_imputation.py
python scripts/05_quality_checks.py
python scripts/generate_notebook.py
```

- 因 `data/raw/` 已随库缓存真实裁剪版 GeoTIFF/GPKG 与官方 `MTL.txt`，上述 5 步脚本可在本地直接秒级/分钟级完整复跑；若删去本地缓存，脚本也会自动通过 `data_source_manifest.json` 中记录的公开不可变接口重新获取。
- **分析范围限定**：单日单景（`2023-06-02 10:51 BJT`）探索性空间关联；正式建模只使用 `is_naturally_missing == 0` 主样本与因变量 `observed_LST`，不做因果、全年或人体热健康风险推断。
