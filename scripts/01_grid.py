"""
01_grid.py
--------------------------------------------------------------------------------
Step 1：基于真实深圳市行政边界在 EPSG:32649 中构建严格 500m × 500m 方格网

数据源：
- 阿里云 DataV GeoAtlas 深圳市标准行政区划（adcode 440300，含 9 个正式区级行政区；
  注：大鹏新区在民政部标准行政区划编码中归入龙岗区 440307）
- 下载链接：https://geo.datav.aliyun.com/areas_v3/bound/440300_full.json

输出文件：
- data/intermediate/sz_utm500_grid.gpkg        (EPSG:32649 真实裁剪格网)
- data/processed/shenzhen_utm500_grid.geojson  (OGC:CRS84 / WGS84 格网多边形)
--------------------------------------------------------------------------------
"""

import json
import math
import os
import geopandas as gpd
import numpy as np
import requests
from shapely.geometry import box

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOUNDARY_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "boundaries")
INTER_DIR = os.path.join(PROJECT_ROOT, "data", "intermediate")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

BOUNDARY_URL = "https://geo.datav.aliyun.com/areas_v3/bound/440300_full.json"
BOUNDARY_PATH = os.path.join(BOUNDARY_DIR, "shenzhen_440300_datav.geojson")

GRID_SIZE_M = 500.0
MIN_SLIVER_AREA_M2 = 100.0  # 剔除面积 < 100 m² (0.04% 像元) 的纯几何边界碎屑


def ensure_boundary() -> str:
    os.makedirs(BOUNDARY_DIR, exist_ok=True)
    if not os.path.exists(BOUNDARY_PATH):
        print(f"正在下载深圳市真实行政边界: {BOUNDARY_URL}")
        r = requests.get(BOUNDARY_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        with open(BOUNDARY_PATH, "w", encoding="utf-8") as f:
            f.write(r.text)
    return BOUNDARY_PATH


def main() -> None:
    os.makedirs(INTER_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    boundary_file = ensure_boundary()
    districts_wgs84 = gpd.read_file(boundary_file)
    districts_utm = districts_wgs84.to_crs("EPSG:32649")
    districts_utm["geometry"] = districts_utm.geometry.buffer(0)

    sz_union = (
        districts_utm.geometry.union_all()
        if hasattr(districts_utm.geometry, "union_all")
        else districts_utm.geometry.unary_union
    )
    minx, miny, maxx, maxy = sz_union.bounds

    x_start = math.floor(minx / GRID_SIZE_M) * GRID_SIZE_M
    y_start = math.floor(miny / GRID_SIZE_M) * GRID_SIZE_M
    xs = np.arange(x_start, maxx, GRID_SIZE_M)
    ys = np.arange(y_start, maxy, GRID_SIZE_M)

    print("=" * 80)
    print("Step 1：在 EPSG:32649 中构建严格 500m × 500m 方格网并按真实市界裁剪")
    print("=" * 80)
    print(f"深圳市 UTM 49N 范围: X=[{minx:.1f}, {maxx:.1f}], Y=[{miny:.1f}, {maxy:.1f}]")
    print(f"候选规则格网数: {len(xs)} × {len(ys)} = {len(xs) * len(ys)}")

    records = []
    # 构建 500m 方格并先做外接相交预筛，再裁剪与行政区面积归属
    dist_geoms = list(zip(districts_utm["name"].tolist(), districts_utm["adcode"].astype(str).tolist(), districts_utm.geometry.tolist()))

    from shapely.prepared import prep
    sz_prep = prep(sz_union)

    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            cell = box(x, y, x + GRID_SIZE_M, y + GRID_SIZE_M)
            if not sz_prep.intersects(cell):
                continue

            if sz_prep.contains(cell):
                clipped = cell
                is_edge = 0
            else:
                clipped = cell.intersection(sz_union)
                if clipped.is_empty:
                    continue
                is_edge = 1

            area_m2 = float(clipped.area)
            if area_m2 < MIN_SLIVER_AREA_M2:
                continue

            if area_m2 >= 249999.0:
                is_edge = 0

            # 最大相交面积归属行政区
            best_name = None
            best_adcode = None
            best_area = -1.0
            for d_name, d_code, d_geom in dist_geoms:
                if not d_geom.intersects(clipped):
                    continue
                inter_a = float(d_geom.intersection(clipped).area)
                if inter_a > best_area:
                    best_area = inter_a
                    best_name = d_name
                    best_adcode = d_code

            cent = clipped.centroid
            records.append(
                {
                    "grid_id": f"SZ_UTM500_{ix:03d}_{iy:03d}",
                    "cell_col": int(ix),
                    "cell_row": int(iy),
                    "district": best_name,
                    "adcode": best_adcode,
                    "is_edge_cell": int(is_edge),
                    "grid_area_m2": round(area_m2, 2),
                    "grid_area_km2": round(area_m2 / 1e6, 6),
                    "utm_x_m": round(float(cent.x), 2),
                    "utm_y_m": round(float(cent.y), 2),
                    "geometry": clipped,
                }
            )

    gdf_utm = gpd.GeoDataFrame(records, crs="EPSG:32649")
    centroids_wgs = gpd.GeoSeries(gdf_utm.geometry.centroid, crs="EPSG:32649").to_crs("EPSG:4326")
    gdf_utm["longitude"] = centroids_wgs.x.round(6)
    gdf_utm["latitude"] = centroids_wgs.y.round(6)
    gdf_wgs = gdf_utm.to_crs("EPSG:4326")

    n_total = len(gdf_utm)
    n_full = int((gdf_utm["is_edge_cell"] == 0).sum())
    n_edge = int((gdf_utm["is_edge_cell"] == 1).sum())
    print(f"裁剪后有效网格总数: {n_total} (完整 500m×500m 格: {n_full}, 边界裁剪边缘格: {n_edge})")
    print(
        f"面积分布 (km²): min={gdf_utm['grid_area_km2'].min():.6f}, "
        f"median={gdf_utm['grid_area_km2'].median():.6f}, "
        f"max={gdf_utm['grid_area_km2'].max():.6f}, "
        f"总覆盖面积={gdf_utm['grid_area_km2'].sum():.2f} km²"
    )
    print("各区网格数与覆盖面积:")
    print(gdf_utm.groupby("district")["grid_area_km2"].agg(["count", "sum"]).round(2).to_string())

    gpkg_path = os.path.join(INTER_DIR, "sz_utm500_grid.gpkg")
    gdf_utm.to_file(gpkg_path, driver="GPKG")
    print(f"\n已保存 UTM 49N 中间格网: {gpkg_path}")

    geojson_path = os.path.join(PROCESSED_DIR, "shenzhen_utm500_grid.geojson")
    gdf_wgs.to_file(geojson_path, driver="GeoJSON")
    print(f"已保存 WGS84 GeoJSON 格网: {geojson_path}\n")


if __name__ == "__main__":
    main()
