"""
02_landsat_lst_ndvi.py
--------------------------------------------------------------------------------
Step 2：从真实 USGS/NASA Landsat 8 Collection 2 Level-2 影像提取 LST 与 NDVI

选定真实影像：
- Scene ID: LC08_L2SP_122044_20230602_02_T1
- 传感器：Landsat 8 OLI / TIRS (WRS-2 Path 122 / Row 044)
- 采集时间：2023-06-02 02:51:25 UTC（北京时间 10:51:25）
- 数据源：Microsoft Planetary Computer STAC (landsat-c2-l2) / USGS Collection 2 L2

处理口径：
1. 下载并本地缓存深圳范围真实的 ST_B10 (lwir11)、SR_B4 (red)、SR_B5 (nir08)、QA_PIXEL (qa_pixel)
   及完整官方元数据 MTL.json / MTL.txt；
2. 严格读取 MTL 缩放参数计算：
   - LST_C = DN_ST_B10 * 0.00341802 + 149.0 - 273.15
   - SR = DN * 0.0000275 - 0.2
   - NDVI = (SR_B5 - SR_B4) / (SR_B5 + SR_B4)
3. QA_PIXEL 掩膜剔除：Bit 0 (Fill), Bit 1 (Dilated Cloud), Bit 2 (Cirrus),
   Bit 3 (Cloud), Bit 4 (Cloud Shadow), Bit 5 (Snow)；
4. 网格统计口径：
   - 有效像元占比阈值 >= 50%（valid_pixels / total_cell_pixels >= 0.50）；
   - LST 取有效像元中位数（median，抑制极端热异常噪点）；
   - NDVI 取有效像元算术均值（mean）；
   - 逐格记录总像元数、景内像元数、有效像元数、有效比例与精确缺失原因。

输出文件：
- data/raw/landsat/LC08_L2SP_122044_20230602_02_T1/*  (真实裁剪波段 + MTL)
- data/intermediate/landsat_grid_stats.csv            (逐格 QA 像元计数、LST 与 NDVI)
--------------------------------------------------------------------------------
"""

import json
import os
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s

SCENE_ID = "LC08_L2SP_122044_20230602_02_T1"
STAC_ITEM_URL = f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2/items/{SCENE_ID}"
SAS_TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsat-c2-l2"

VALID_PIXEL_THRESHOLD = 0.50
QA_BAD_BITS = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANDSAT_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "landsat", SCENE_ID)
GRID_GPKG = os.path.join(PROJECT_ROOT, "data", "intermediate", "sz_utm500_grid.gpkg")
OUT_CSV = os.path.join(PROJECT_ROOT, "data", "intermediate", "landsat_grid_stats.csv")

ASSETS_NEEDED = {
    "lwir11": f"{SCENE_ID}_ST_B10_sz.tif",
    "red": f"{SCENE_ID}_SR_B4_sz.tif",
    "nir08": f"{SCENE_ID}_SR_B5_sz.tif",
    "qa_pixel": f"{SCENE_ID}_QA_PIXEL_sz.tif",
}


def download_landsat_assets(bounds_utm: tuple[float, float, float, float]) -> tuple[dict[str, str], str]:
    os.makedirs(LANDSAT_DIR, exist_ok=True)
    stac_cache = os.path.join(LANDSAT_DIR, f"{SCENE_ID}_stac_item.json")
    mtl_txt_path = os.path.join(LANDSAT_DIR, f"{SCENE_ID}_MTL.txt")
    mtl_xml_path = os.path.join(LANDSAT_DIR, f"{SCENE_ID}_MTL.xml")

    need_fetch = not all(os.path.exists(os.path.join(LANDSAT_DIR, fn)) for fn in ASSETS_NEEDED.values())
    if not os.path.exists(mtl_txt_path) or not os.path.exists(mtl_xml_path) or not os.path.exists(stac_cache):
        need_fetch = True

    if need_fetch:
        sess = make_session()
        print(f"正在从 Planetary Computer STAC 获取 {SCENE_ID} 元数据与 SAS 令牌...")
        if os.path.exists(stac_cache):
            with open(stac_cache, "r", encoding="utf-8") as f:
                item = json.load(f)
        else:
            item = sess.get(STAC_ITEM_URL, timeout=30).json()
            with open(stac_cache, "w", encoding="utf-8") as f:
                json.dump(item, f, ensure_ascii=False, indent=2)

        tok = sess.get(SAS_TOKEN_URL, timeout=30).json()["token"]

        for meta_key, meta_path in [("mtl.txt", mtl_txt_path), ("mtl.xml", mtl_xml_path)]:
            if not os.path.exists(meta_path):
                r = sess.get(item["assets"][meta_key]["href"] + "?" + tok, timeout=60)
                r.raise_for_status()
                with open(meta_path, "wb") as f:
                    f.write(r.content)
                print(f"  已保存官方元数据: {meta_path}")

        minx, miny, maxx, maxy = bounds_utm
        pad = 300.0
        for asset_key, out_name in ASSETS_NEEDED.items():
            out_tif = os.path.join(LANDSAT_DIR, out_name)
            if os.path.exists(out_tif):
                continue
            href = item["assets"][asset_key]["href"] + "?" + tok
            print(f"  正在裁剪下载真实波段 {asset_key} -> {out_name} ...")
            for attempt in range(5):
                try:
                    with rasterio.Env(
                        GDAL_HTTP_MAX_RETRY="5",
                        GDAL_HTTP_RETRY_DELAY="2",
                        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    ):
                        with rasterio.open(href) as src:
                            assert str(src.crs) == "EPSG:32649", f"预期 EPSG:32649，实际 {src.crs}"
                            win = from_bounds(minx - pad, miny - pad, maxx + pad, maxy + pad, src.transform)
                            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height)).round_offsets().round_lengths()
                            data = src.read(1, window=win)
                            profile = src.profile.copy()
                            profile.update(
                                height=data.shape[0],
                                width=data.shape[1],
                                transform=src.window_transform(win),
                                compress="deflate",
                                tiled=True,
                            )
                            with rasterio.open(out_tif, "w", **profile) as dst:
                                dst.write(data, 1)
                    break
                except Exception as exc:
                    if attempt == 4:
                        raise
                    print(f"    重试 ({attempt + 1}/4): {exc}")

    paths = {k: os.path.join(LANDSAT_DIR, v) for k, v in ASSETS_NEEDED.items()}
    return paths, mtl_txt_path


def parse_mtl_scaling(mtl_txt_path: str) -> dict[str, float]:
    groups: dict[str, dict[str, str]] = {}
    cur_group = None
    with open(mtl_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("GROUP ="):
                cur_group = s.split("=", 1)[1].strip()
                groups.setdefault(cur_group, {})
            elif s.startswith("END_GROUP ="):
                cur_group = None
            elif "=" in s and cur_group is not None:
                k, v = s.split("=", 1)
                groups[cur_group][k.strip()] = v.strip().strip('"')

    l2_sr = groups["LEVEL2_SURFACE_REFLECTANCE_PARAMETERS"]
    l2_st = groups["LEVEL2_SURFACE_TEMPERATURE_PARAMETERS"]
    return {
        "st_mult": float(l2_st["TEMPERATURE_MULT_BAND_ST_B10"]),
        "st_add": float(l2_st["TEMPERATURE_ADD_BAND_ST_B10"]),
        "sr_mult_b4": float(l2_sr["REFLECTANCE_MULT_BAND_4"]),
        "sr_add_b4": float(l2_sr["REFLECTANCE_ADD_BAND_4"]),
        "sr_mult_b5": float(l2_sr["REFLECTANCE_MULT_BAND_5"]),
        "sr_add_b5": float(l2_sr["REFLECTANCE_ADD_BAND_5"]),
    }


def main() -> None:
    print("=" * 80)
    print(f"Step 2：提取真实 Landsat 8 C2 L2 ({SCENE_ID}) LST 与 NDVI")
    print("=" * 80)

    gdf = gpd.read_file(GRID_GPKG)
    assert str(gdf.crs) == "EPSG:32649"
    n_grids = len(gdf)

    paths, mtl_json_path = download_landsat_assets(tuple(gdf.total_bounds))
    scale = parse_mtl_scaling(mtl_json_path)
    print(
        f"MTL 缩放系数: ST_B10 mult={scale['st_mult']}, add={scale['st_add']} | "
        f"SR mult={scale['sr_mult_b4']}, add={scale['sr_add_b4']}"
    )

    with rasterio.open(paths["lwir11"]) as src_st:
        st_raw = src_st.read(1)
        transform = src_st.transform
        shape = (src_st.height, src_st.width)

    with rasterio.open(paths["red"]) as src_b4:
        b4_raw = src_b4.read(1)
    with rasterio.open(paths["nir08"]) as src_b5:
        b5_raw = src_b5.read(1)
    with rasterio.open(paths["qa_pixel"]) as src_qa:
        qa_raw = src_qa.read(1)

    # 物理转换与 QA_PIXEL 掩膜
    in_swath = (qa_raw & (1 << 0)) == 0
    qa_clear = (qa_raw & QA_BAD_BITS) == 0

    lst_c = np.full(shape, np.nan, dtype=np.float64)
    valid_lst_mask = qa_clear & (st_raw > 0)
    lst_c[valid_lst_mask] = st_raw[valid_lst_mask] * scale["st_mult"] + scale["st_add"] - 273.15

    sr_b4 = b4_raw.astype(np.float64) * scale["sr_mult_b4"] + scale["sr_add_b4"]
    sr_b5 = b5_raw.astype(np.float64) * scale["sr_mult_b5"] + scale["sr_add_b5"]
    valid_sr_mask = (
        qa_clear
        & (b4_raw > 0)
        & (b5_raw > 0)
        & (sr_b4 >= 0.0)
        & (sr_b4 <= 1.0)
        & (sr_b5 >= 0.0)
        & (sr_b5 <= 1.0)
        & ((sr_b5 + sr_b4) > 1e-6)
    )
    ndvi_arr = np.full(shape, np.nan, dtype=np.float64)
    ndvi_arr[valid_sr_mask] = np.clip(
        (sr_b5[valid_sr_mask] - sr_b4[valid_sr_mask]) / (sr_b5[valid_sr_mask] + sr_b4[valid_sr_mask]),
        -1.0,
        1.0,
    )

    # 将 1..N 网格索引栅格化至 Landsat 30m 像元（像素中心在多边形内）
    shapes = [(geom, idx + 1) for idx, geom in enumerate(gdf.geometry)]
    grid_idx_raster = rasterize(
        shapes=shapes,
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="int32",
        all_touched=False,
    )

    # 一次性分组统计每个网格的 30m 像元
    flat_idx = grid_idx_raster.ravel()
    nonzero = flat_idx > 0
    cell_ids = flat_idx[nonzero] - 1

    df_px = pd.DataFrame(
        {
            "cell_idx": cell_ids,
            "in_swath": in_swath.ravel()[nonzero].astype(np.int32),
            "qa_clear": qa_clear.ravel()[nonzero].astype(np.int32),
            "lst_c": lst_c.ravel()[nonzero],
            "ndvi": ndvi_arr.ravel()[nonzero],
        }
    )

    grouped = df_px.groupby("cell_idx")
    total_px = grouped["in_swath"].count()
    swath_px = grouped["in_swath"].sum()
    clear_px = grouped["qa_clear"].sum()
    lst_stats = grouped["lst_c"].agg(["count", "median", "mean", "std"])
    ndvi_stats = grouped["ndvi"].agg(["count", "mean", "median"])

    out_rows = []
    for i in range(n_grids):
        gid = gdf.loc[i, "grid_id"]
        tot = int(total_px.get(i, 0))
        sw = int(swath_px.get(i, 0))
        clr = int(clear_px.get(i, 0))
        v_lst = int(lst_stats.loc[i, "count"]) if i in lst_stats.index else 0
        v_ndvi = int(ndvi_stats.loc[i, "count"]) if i in ndvi_stats.index else 0

        r_lst = (v_lst / tot) if tot > 0 else 0.0
        r_ndvi = (v_ndvi / tot) if tot > 0 else 0.0

        if tot == 0:
            reason = "no_30m_pixel_center_in_sliver"
        elif sw == 0:
            reason = "outside_swath"
        elif (sw / tot) < VALID_PIXEL_THRESHOLD:
            reason = "partial_swath_below_50pct"
        elif r_lst < VALID_PIXEL_THRESHOLD:
            reason = "qa_cloud_or_shadow_below_50pct"
        else:
            reason = "none"

        obs_lst = round(float(lst_stats.loc[i, "median"]), 3) if (reason == "none" and v_lst > 0) else np.nan
        lst_mean = round(float(lst_stats.loc[i, "mean"]), 3) if (reason == "none" and v_lst > 0) else np.nan
        lst_std = round(float(lst_stats.loc[i, "std"]), 3) if (reason == "none" and v_lst > 1) else np.nan

        if tot > 0 and r_ndvi >= VALID_PIXEL_THRESHOLD and v_ndvi > 0:
            ndvi_mean = round(float(ndvi_stats.loc[i, "mean"]), 4)
        else:
            ndvi_mean = np.nan

        out_rows.append(
            {
                "grid_id": gid,
                "source_scene_id": SCENE_ID,
                "acquisition_date": "2023-06-02",
                "total_landsat_pixels": tot,
                "in_swath_pixels": sw,
                "qa_clear_pixels": clr,
                "valid_lst_pixels": v_lst,
                "valid_lst_ratio": round(r_lst, 4),
                "valid_ndvi_pixels": v_ndvi,
                "valid_ndvi_ratio": round(r_ndvi, 4),
                "observed_LST": obs_lst,
                "lst_mean_c": lst_mean,
                "lst_std_c": lst_std,
                "ndvi": ndvi_mean,
                "lst_missing_reason": reason,
            }
        )

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    n_obs = int(out_df["observed_LST"].notna().sum())
    print(f"\n提取完成！总网格数: {n_grids} | 有效观测 LST 网格: {n_obs} ({n_obs / n_grids * 100:.2f}%)")
    print("缺失原因分布:")
    print(out_df["lst_missing_reason"].value_counts().to_string())
    print(f"有效观测 LST 范围: {out_df['observed_LST'].min():.2f} ~ {out_df['observed_LST'].max():.2f} ℃ (均值 {out_df['observed_LST'].mean():.2f} ℃)")
    print(f"有效观测 NDVI 范围: {out_df['ndvi'].min():.4f} ~ {out_df['ndvi'].max():.4f} (均值 {out_df['ndvi'].mean():.4f})")
    print(f"已保存 Landsat 中间统计表: {OUT_CSV}\n")


if __name__ == "__main__":
    main()
