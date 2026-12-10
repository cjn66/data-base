"""
03_covariates_zonal_stats.py
--------------------------------------------------------------------------------
Step 3：从真实 ESA WorldCover 10m、NASA NASADEM/SRTM 30m 与 WorldPop 2023 提取网格协变量

数据源：
1. 土地覆被：ESA WorldCover 2021 v200 (10m)
   - https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N21E111_Map.tif
   - https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N21E114_Map.tif
   - 映射口径（分母为网格内有效陆海像元总数 wc_valid_pixels，非硬编码 2500）：
     * vegetation_fraction: Classes {10, 20, 30, 40}
     * impervious_surface_ratio: Class {50}
     * water_ratio: Classes {80, 90, 95} (含 Class 95 红树林湿地)
     * bare_soil_ratio: Classes {60, 100} (排除 NoData=0 与 Class 70 冰雪)
2. 数字高程：NASA NASADEM HGT V001 (30m, SRTMGL1 再处理产品)
   - Planetary Computer STAC: nasadem (NASADEM_HGT_n22e113, NASADEM_HGT_n22e114)
   - 重投影至 EPSG:32649 (30m, 双线性重采样)，统计每格均值与中位高程
3. 人口分布：Kontur Population China 400m H3 Hexagons (2023-11-01)
   - 数据源：HDX / Kontur Public AWS S3 (`kontur_population_CN_20231101.gpkg.gz`, 已按深圳市范围裁剪为 `shenzhen_kontur_population_2023.gpkg`)
   - 空间分辨率：H3 Resolution 8 六边形（约 400m，单格面积约 0.14 km²，高于 500m 目标网格分辨率）
   - 汇总口径：在 EPSG:32649 下与 500m×500m 网格做精确多边形相交面积加权求和（保证人口总量严格守恒），再除以网格真实面积得到 pop_density_per_km2

注：依据补件要求，当前无权威可核验的深圳全部城中村矢量边界，不构造人工热点城中村字段。

输出文件：
- data/intermediate/covariates_grid_stats.csv
--------------------------------------------------------------------------------
"""

import os
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.merge import merge
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds
import requests
from requests.adapters import HTTPAdapter
from shapely.geometry import box
from urllib3.util.retry import Retry

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID_GPKG = os.path.join(PROJECT_ROOT, "data", "intermediate", "sz_utm500_grid.gpkg")
WC_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "worldcover")
DEM_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "dem")
POP_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "population")
OUT_CSV = os.path.join(PROJECT_ROOT, "data", "intermediate", "covariates_grid_stats.csv")

WC_MERGED_UTM = os.path.join(WC_DIR, "shenzhen_worldcover_2021_v200_10m_utm49n.tif")
DEM_MERGED_UTM = os.path.join(DEM_DIR, "shenzhen_nasadem_30m_utm49n.tif")
KONTUR_SZ_GPKG = os.path.join(POP_DIR, "shenzhen_kontur_population_2023.gpkg")


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=5, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def crop_and_merge_to_utm(urls: list[str], bounds_wgs: tuple[float, float, float, float], out_utm_tif: str, target_res: float, resampling: Resampling, dst_nodata) -> str:
    if os.path.exists(out_utm_tif):
        return out_utm_tif
    os.makedirs(os.path.dirname(out_utm_tif), exist_ok=True)
    minx, miny, maxx, maxy = bounds_wgs
    pad = 0.03

    tmp_files = []
    for idx, url in enumerate(urls):
        tmp_p = out_utm_tif + f".part{idx}.tif"
        print(f"  正在窗口读取并缓存切片 ({idx + 1}/{len(urls)})...")
        for attempt in range(5):
            try:
                with rasterio.Env(
                    GDAL_HTTP_MAX_RETRY="5",
                    GDAL_HTTP_RETRY_DELAY="2",
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                ):
                    with rasterio.open(url) as src:
                        win = from_bounds(minx - pad, miny - pad, maxx + pad, maxy + pad, src.transform)
                        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height)).round_offsets().round_lengths()
                        if win.width <= 0 or win.height <= 0:
                            break
                        arr = src.read(1, window=win)
                        prof = src.profile.copy()
                        prof.update(height=arr.shape[0], width=arr.shape[1], transform=src.window_transform(win), compress="deflate", tiled=True)
                        with rasterio.open(tmp_p, "w", **prof) as dst:
                            dst.write(arr, 1)
                        tmp_files.append(tmp_p)
                break
            except Exception as exc:
                if attempt == 4:
                    raise
                print(f"    重试 ({attempt + 1}/4): {exc}")

    srcs = [rasterio.open(p) for p in tmp_files]
    mosaic, mosaic_trans = merge(srcs)
    src_crs = srcs[0].crs
    src_nodata = srcs[0].nodata
    src_dtype = mosaic.dtype
    for s in srcs:
        s.close()

    dst_crs = "EPSG:32649"
    h_m, w_m = mosaic.shape[1], mosaic.shape[2]
    left, top = mosaic_trans.c, mosaic_trans.f
    right = left + w_m * mosaic_trans.a
    bottom = top + h_m * mosaic_trans.e
    dst_trans, dst_w, dst_h = calculate_default_transform(
        src_crs, dst_crs, w_m, h_m, left, bottom, right, top, resolution=(target_res, target_res)
    )

    dst_arr = np.full((dst_h, dst_w), dst_nodata, dtype=src_dtype)
    reproject(
        source=mosaic[0],
        destination=dst_arr,
        src_transform=mosaic_trans,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=dst_trans,
        dst_crs=dst_crs,
        dst_nodata=dst_nodata,
        resampling=resampling,
    )

    with rasterio.open(
        out_utm_tif,
        "w",
        driver="GTiff",
        height=dst_h,
        width=dst_w,
        count=1,
        dtype=src_dtype,
        crs=dst_crs,
        transform=dst_trans,
        nodata=dst_nodata,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(dst_arr, 1)

    for p in tmp_files:
        if os.path.exists(p):
            os.remove(p)

    print(f"  已生成 UTM 49N 栅格: {out_utm_tif} ({dst_w}×{dst_h})")
    return out_utm_tif


def extract_worldcover(gdf_utm: gpd.GeoDataFrame, bounds_wgs: tuple[float, float, float, float]) -> pd.DataFrame:
    print("\n[1/3] 处理 ESA WorldCover 2021 v200 (10m)...")
    wc_urls = [
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N21E111_Map.tif",
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N21E114_Map.tif",
    ]
    crop_and_merge_to_utm(wc_urls, bounds_wgs, WC_MERGED_UTM, target_res=10.0, resampling=Resampling.nearest, dst_nodata=0)

    with rasterio.open(WC_MERGED_UTM) as src:
        wc = src.read(1)
        transform = src.transform
        shape = (src.height, src.width)

    shapes = [(geom, idx + 1) for idx, geom in enumerate(gdf_utm.geometry)]
    idx_raster = rasterize(shapes=shapes, out_shape=shape, transform=transform, fill=0, dtype="int32", all_touched=False)

    flat_idx = idx_raster.ravel()
    nz = flat_idx > 0
    cell_ids = flat_idx[nz] - 1
    vals = wc.ravel()[nz]

    # 有效分类：排除 NoData (0) 与 Snow/Ice (70)
    valid = (vals != 0) & (vals != 70)
    cell_v = cell_ids[valid]
    cls_v = vals[valid]

    n_grids = len(gdf_utm)
    veg_mask = np.isin(cls_v, [10, 20, 30, 40])
    imp_mask = cls_v == 50
    wat_mask = np.isin(cls_v, [80, 90, 95])
    bare_mask = np.isin(cls_v, [60, 100])

    tot_cnt = np.bincount(cell_v, minlength=n_grids)
    veg_cnt = np.bincount(cell_v[veg_mask], minlength=n_grids)
    imp_cnt = np.bincount(cell_v[imp_mask], minlength=n_grids)
    wat_cnt = np.bincount(cell_v[wat_mask], minlength=n_grids)
    bare_cnt = np.bincount(cell_v[bare_mask], minlength=n_grids)

    # 极小边缘碎片若中心未落入 10m 像元，则用 all_touched=True 补充提取
    zero_cells = np.where(tot_cnt == 0)[0]
    if len(zero_cells) > 0:
        for i in zero_cells:
            sub_r = rasterize(
                [(gdf_utm.geometry.iloc[i], 1)],
                out_shape=shape,
                transform=transform,
                fill=0,
                dtype="uint8",
                all_touched=True,
            )
            sub_vals = wc[sub_r == 1]
            sub_vals = sub_vals[(sub_vals != 0) & (sub_vals != 70)]
            if len(sub_vals) > 0:
                tot_cnt[i] = len(sub_vals)
                veg_cnt[i] = int(np.isin(sub_vals, [10, 20, 30, 40]).sum())
                imp_cnt[i] = int((sub_vals == 50).sum())
                wat_cnt[i] = int(np.isin(sub_vals, [80, 90, 95]).sum())
                bare_cnt[i] = int(np.isin(sub_vals, [60, 100]).sum())

    rows = []
    for i in range(n_grids):
        tot = int(tot_cnt[i])
        if tot > 0:
            v_r = round(float(veg_cnt[i] / tot), 4)
            i_r = round(float(imp_cnt[i] / tot), 4)
            w_r = round(float(wat_cnt[i] / tot), 4)
            b_r = round(max(0.0, 1.0 - (v_r + i_r + w_r)), 4)
            if v_r >= 0.50:
                lc_type = "生态绿地/林地"
            elif w_r >= 0.50:
                lc_type = "水体湿地"
            elif i_r >= 0.50:
                lc_type = "建设硬化区"
            elif b_r >= 0.30:
                lc_type = "裸地/稀疏植被"
            else:
                lc_type = "混合城市下垫面"
        else:
            v_r = i_r = w_r = b_r = np.nan
            lc_type = "无有效像元"
        rows.append(
            {
                "grid_id": gdf_utm.loc[i, "grid_id"],
                "wc_valid_pixels": tot,
                "wc_veg_pixels": int(veg_cnt[i]),
                "wc_imp_pixels": int(imp_cnt[i]),
                "wc_water_pixels": int(wat_cnt[i]),
                "wc_bare_pixels": int(bare_cnt[i]),
                "vegetation_fraction": v_r,
                "impervious_surface_ratio": i_r,
                "water_ratio": w_r,
                "bare_soil_ratio": b_r,
                "land_cover_type": lc_type,
            }
        )
    return pd.DataFrame(rows)


def download_resumable(url: str, out_path: str, chunk_bytes: int = 2 * 1024 * 1024) -> None:
    import subprocess
    head_r = make_session().head(url, timeout=30)
    head_r.raise_for_status()
    total = int(head_r.headers["Content-Length"])
    for attempt in range(40):
        pos = os.path.getsize(out_path) if os.path.exists(out_path) else 0
        if pos >= total:
            return
        end = min(total - 1, pos + chunk_bytes - 1)
        tmp = out_path + ".part"
        subprocess.run(
            ["curl.exe", "-s", "--fail", "-L", "-r", f"{pos}-{end}", "-o", tmp, url, "--max-time", "45"],
            check=False,
        )
        if os.path.exists(tmp) and os.path.getsize(tmp) > 0:
            with open(out_path, "ab") as dst, open(tmp, "rb") as src:
                dst.write(src.read())
            os.remove(tmp)
    assert os.path.getsize(out_path) == total, f"下载未完成: {out_path}"


def extract_nasadem(gdf_utm: gpd.GeoDataFrame, bounds_wgs: tuple[float, float, float, float]) -> pd.DataFrame:
    print("\n[2/3] 处理 NASA NASADEM 30m (SRTM 再处理高程数据)...")
    if not os.path.exists(DEM_MERGED_UTM):
        os.makedirs(DEM_DIR, exist_ok=True)
        sess = make_session()
        tok = sess.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/nasadem", timeout=30).json()["token"]
        local_tiles = []
        for tid in ["NASADEM_HGT_n22e113", "NASADEM_HGT_n22e114"]:
            item = sess.get(f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/nasadem/items/{tid}", timeout=30).json()
            href = item["assets"]["elevation"]["href"] + "?" + tok
            tile_local = os.path.join(DEM_DIR, f"{tid}.tif")
            if not os.path.exists(tile_local):
                print(f"  正在分片下载 {tid}.tif ...")
                download_resumable(href, tile_local)
            local_tiles.append(tile_local)
        crop_and_merge_to_utm(local_tiles, bounds_wgs, DEM_MERGED_UTM, target_res=30.0, resampling=Resampling.bilinear, dst_nodata=-32768)
        for t in local_tiles:
            if os.path.exists(t):
                os.remove(t)

    with rasterio.open(DEM_MERGED_UTM) as src:
        dem = src.read(1).astype(np.float64)
        nodata = src.nodata
        transform = src.transform
        shape = (src.height, src.width)

    dem[dem == nodata] = np.nan
    shapes = [(geom, idx + 1) for idx, geom in enumerate(gdf_utm.geometry)]
    idx_raster = rasterize(shapes=shapes, out_shape=shape, transform=transform, fill=0, dtype="int32", all_touched=False)

    flat_idx = idx_raster.ravel()
    nz = flat_idx > 0
    df_dem = pd.DataFrame({"cell_idx": flat_idx[nz] - 1, "elev": dem.ravel()[nz]})
    grp = df_dem.groupby("cell_idx")["elev"].agg(["count", "mean", "median"])

    n_grids = len(gdf_utm)
    zero_cells = [i for i in range(n_grids) if i not in grp.index or grp.loc[i, "count"] == 0]
    fallback = {}
    for i in zero_cells:
        sub_r = rasterize([(gdf_utm.geometry.iloc[i], 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8", all_touched=True)
        sub_vals = dem[sub_r == 1]
        sub_vals = sub_vals[~np.isnan(sub_vals)]
        if len(sub_vals) > 0:
            fallback[i] = (len(sub_vals), float(np.mean(sub_vals)), float(np.median(sub_vals)))

    rows = []
    for i in range(n_grids):
        if i in grp.index and grp.loc[i, "count"] > 0:
            cnt = int(grp.loc[i, "count"])
            e_mean = round(float(grp.loc[i, "mean"]), 2)
            e_med = round(float(grp.loc[i, "median"]), 2)
        elif i in fallback:
            cnt, em, emd = fallback[i]
            e_mean = round(em, 2)
            e_med = round(emd, 2)
        else:
            cnt = 0
            e_mean = e_med = np.nan
        rows.append(
            {
                "grid_id": gdf_utm.loc[i, "grid_id"],
                "dem_valid_pixels": cnt,
                "elevation_m": e_mean,
                "elevation_median_m": e_med,
            }
        )
    return pd.DataFrame(rows)


def extract_population(gdf_utm: gpd.GeoDataFrame) -> pd.DataFrame:
    print("\n[3/3] 处理 Kontur Population China 2023 (400m H3 六边形面积加权人口统计)...")
    assert os.path.exists(KONTUR_SZ_GPKG), f"未找到深圳 Kontur 人口文件: {KONTUR_SZ_GPKG}"
    kp = gpd.read_file(KONTUR_SZ_GPKG).to_crs("EPSG:32649")
    kp["hex_area_m2"] = kp.geometry.area

    inter = gpd.overlay(
        gdf_utm[["grid_id", "grid_area_km2", "geometry"]],
        kp[["population", "hex_area_m2", "geometry"]],
        how="intersection",
    )
    inter["weighted_pop"] = inter["population"].astype(float) * (inter.geometry.area / inter["hex_area_m2"])
    pop_by_grid = inter.groupby("grid_id")["weighted_pop"].sum()

    out = pd.DataFrame({"grid_id": gdf_utm["grid_id"]})
    out["grid_population"] = out["grid_id"].map(pop_by_grid).fillna(0.0).round(2)
    out["pop_density_per_km2"] = (out["grid_population"] / gdf_utm["grid_area_km2"].values).round(2)

    print(f"  深圳市域格网总人口 (Kontur 2023 H3-400m): {out['grid_population'].sum():,.0f} 人")
    return out


def main() -> None:
    print("=" * 80)
    print("Step 3：提取真实土地覆被、高程与人口协变量（严格基于裁剪后 500m×500m 格网）")
    print("=" * 80)

    gdf_utm = gpd.read_file(GRID_GPKG)
    gdf_wgs = gdf_utm.to_crs("EPSG:4326")
    bounds_wgs = tuple(gdf_wgs.total_bounds)

    df_wc = extract_worldcover(gdf_utm, bounds_wgs)
    df_dem = extract_nasadem(gdf_utm, bounds_wgs)
    df_pop = extract_population(gdf_utm)

    merged = df_wc.merge(df_dem, on="grid_id", how="left").merge(df_pop, on="grid_id", how="left")
    merged.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"\n已保存协变量中间统计表: {OUT_CSV} (行数={len(merged)}, 列数={merged.shape[1]})")
    print(f"植被比例均值={merged['vegetation_fraction'].mean():.3f}, 不透水面均值={merged['impervious_surface_ratio'].mean():.3f}")
    print(f"海拔范围={merged['elevation_m'].min():.1f} ~ {merged['elevation_m'].max():.1f} m")
    print(f"人口密度均值={merged['pop_density_per_km2'].mean():.1f} 人/km²\n")


if __name__ == "__main__":
    main()
