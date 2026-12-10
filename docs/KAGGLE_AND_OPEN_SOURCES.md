# 真实公开数据源获取指南 (v4.0)

本项目 5 条预处理脚本所读取的真实公开数据集均可通过公开 URL / API 免费免登录下载（原始裁剪副本及官方 `MTL` 已保存在 `data/raw/`，SHA-256 见 `data/raw/data_source_manifest.json`）：

| 数据层 | 数据集与版本 | 不可变产品 ID / 下载链接 |
| :--- | :--- | :--- |
| **深圳市及 9 区边界** | 阿里云 DataV GeoAtlas (`adcode 440300`) | `https://geo.datav.aliyun.com/areas_v3/bound/440300_full.json` |
| **LST 与 NDVI** | USGS Landsat 8 Collection 2 Level-2 | `LC08_L2SP_122044_20230602_02_T1` ([Planetary Computer STAC](https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2/items/LC08_L2SP_122044_20230602_02_T1)) |
| **土地覆被** | ESA WorldCover 10m 2021 v200 | `N21E111` & `N21E114` ([Zenodo DOI: 10.5281/zenodo.7254221](https://zenodo.org/records/7254221) / AWS Open Data S3) |
| **数字高程** | NASA NASADEM HGT V001 (30m) | `NASADEM_HGT_n22e113` & `n22e114` (Planetary Computer STAC `nasadem`) |
| **人口分布** | Kontur Population China 400m H3 (2023-11-01) | [HDX Kontur Dataset](https://data.humdata.org/dataset/kontur-population-dataset) / `kontur_population_CN_20231101.gpkg.gz` |
