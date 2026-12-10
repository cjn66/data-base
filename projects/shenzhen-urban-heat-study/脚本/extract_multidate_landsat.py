"""Extract QA-screened 500m LST/NDVI for one Landsat C2 L2 scene anonymously."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer
import requests
import rasterio
from pystac_client import Client
from rasterio.features import rasterize
from rasterio.windows import from_bounds

BAD = sum(1 << b for b in (0, 1, 2, 3, 4, 5))

def cache_asset(href, destination: Path) -> Path:
    """Resumable 8MB HTTP range download; avoids GDAL's remote-URL issue."""
    probe = requests.get(href, headers={"Range": "bytes=0-0"}, timeout=90)
    probe.raise_for_status()
    total = int(re.search(r"/(\d+)$", probe.headers["Content-Range"]).group(1))
    have = destination.stat().st_size if destination.exists() else 0
    if have > total:
        destination.unlink(); have = 0
    with destination.open("ab" if have else "wb") as handle:
        while have < total:
            end = min(have + 8 * 1024 * 1024 - 1, total - 1)
            response = requests.get(href, headers={"Range": f"bytes={have}-{end}"}, timeout=180)
            response.raise_for_status()
            handle.write(response.content); have += len(response.content)
            print(f"  cached {destination.name}: {have / total:.0%}", flush=True)
    return destination


def read_crop(path, bounds):
    with rasterio.Env(GDAL_FILENAME_IS_UTF8="NO"):
        with rasterio.open(path) as src:
            win=from_bounds(*bounds, src.transform).intersection(rasterio.windows.Window(0,0,src.width,src.height)).round_offsets().round_lengths()
            return src.read(1,window=win),src.window_transform(win),src.crs

def main():
 p=argparse.ArgumentParser();p.add_argument('--scene',required=True);p.add_argument('--grid',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 g=gpd.read_file(a.grid).to_crs('EPSG:32649'); bounds=g.total_bounds
 item=list(Client.open('https://planetarycomputer.microsoft.com/api/stac/v1').search(collections=['landsat-c2-l2'],ids=[a.scene]).items())[0]; item=planetary_computer.sign(item)
 arr={}; transform=None
 cache_dir=Path(a.output).parent / 'raw_cache' / a.scene; cache_dir.mkdir(parents=True,exist_ok=True)
 for key in ('lwir11','red','nir08','qa_pixel'):
  local=cache_asset(item.assets[key].href, cache_dir / f'{key}.tif')
  arr[key],transform,crs=read_crop(str(local),bounds)
 st=arr['lwir11']; b4=arr['red']; b5=arr['nir08']; qa=arr['qa_pixel']; clear=(qa&BAD)==0
 lst=np.where(clear&(st>0),st*.00341802+149-273.15,np.nan); sr4=b4*.0000275-.2;sr5=b5*.0000275-.2; valid=clear&(b4>0)&(b5>0)&(sr4>=0)&(sr4<=1)&(sr5>=0)&(sr5<=1)&((sr4+sr5)>1e-6); ndvi=np.where(valid,(sr5-sr4)/(sr5+sr4),np.nan)
 idx=rasterize([(x,i+1) for i,x in enumerate(g.geometry)],out_shape=st.shape,transform=transform,fill=0,dtype='int32').ravel(); yes=idx>0; cells=idx[yes]-1
 px=pd.DataFrame({'cell':cells,'lst':lst.ravel()[yes],'ndvi':ndvi.ravel()[yes]})
 stats=px.groupby('cell').agg(lst_c=('lst','median'),ndvi=('ndvi','mean'),valid_lst=('lst','count'))
 out=g[['grid_id']].copy();out['scene_id']=a.scene;out['scene_date']=str(item.datetime.date());out['observed_LST']=out.index.map(stats.lst_c);out['ndvi']=out.index.map(stats.ndvi);out['valid_lst_pixels']=out.index.map(stats.valid_lst).fillna(0).astype(int)
 out['is_naturally_missing']=out.observed_LST.isna().astype(int); Path(a.output).parent.mkdir(parents=True,exist_ok=True);out.to_csv(a.output,index=False)
 print({'scene':a.scene,'valid_grids':int((out.is_naturally_missing==0).sum()),'total_grids':len(out)})
if __name__=='__main__':main()
