from pathlib import Path
import pandas as pd,numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
p=Path(__file__).resolve().parent; d=pd.read_csv(p/'model_input.csv');xy=d[['utm_x_m','utm_y_m']].to_numpy();y=d.observed_LST.to_numpy()
models=[('A_NDVI',['ndvi']),('B_NDVI_不透水',['ndvi','impervious_surface_ratio']),('C_加海拔',['ndvi','impervious_surface_ratio','elevation_m']),('D_加人口',['ndvi','impervious_surface_ratio','elevation_m','log_pop_density'])];out=[];folds=[]
for f in sorted(d.spatial_fold.unique()):
 test=np.flatnonzero(d.spatial_fold.to_numpy()==f);others=np.flatnonzero(d.spatial_fold.to_numpy()!=f);distance=NearestNeighbors(n_neighbors=1).fit(xy[test]).kneighbors(xy[others])[0].ravel();train=others[distance>=3000]
 for name,features in models:
  m=RandomForestRegressor(n_estimators=100,min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=-1);m.fit(d.iloc[train][features],y[train]);pred=m.predict(d.iloc[test][features]);error=np.abs(y[test]-pred);out.extend(zip([name]*len(test),[int(f)]*len(test),error));folds.append({'fold':int(f),'model':name,'n_test':len(test),'mae':error.mean()})
 print('fold',f,flush=True)
r=pd.DataFrame(out,columns=['model','fold','abs_error']);s=r.groupby('model',sort=False).agg(n=('abs_error','size'),mae=('abs_error','mean')).reset_index();s.to_csv(p/'feature_group_summary.csv',index=False,encoding='utf-8-sig');pd.DataFrame(folds).to_csv(p/'feature_group_folds.csv',index=False,encoding='utf-8-sig');print(s.to_string(index=False),flush=True)

