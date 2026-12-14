from pathlib import Path
import glob,pandas as pd,numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
p=Path(__file__).resolve().parent; d=pd.read_csv(p/'model_input.csv');xy=d[['utm_x_m','utm_y_m']].to_numpy();y=d.observed_LST.to_numpy();base=['ndvi','impervious_surface_ratio','elevation_m','log_pop_density'];out=[]
for f in sorted(d.spatial_fold.unique()):
 test=np.flatnonzero(d.spatial_fold.to_numpy()==f);others=np.flatnonzero(d.spatial_fold.to_numpy()!=f);distance=NearestNeighbors(n_neighbors=1).fit(xy[test]).kneighbors(xy[others])[0].ravel();train=others[distance>=3000]
 for name,features in [('baseline',base),('plus_bare',base+['bare_soil_ratio'])]:
  model=RandomForestRegressor(n_estimators=100,min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=-1);model.fit(d.iloc[train][features],y[train]);pred=model.predict(d.iloc[test][features]);out.extend(zip([name]*len(test),[int(f)]*len(test),np.abs(y[test]-pred)))
 print(f,flush=True)
r=pd.DataFrame(out,columns=['model','fold','abs_error']);summary=r.groupby('model').agg(n=('abs_error','size'),mae=('abs_error','mean')).reset_index();fold=r.groupby(['model','fold']).agg(n=('abs_error','size'),mae=('abs_error','mean')).reset_index();summary.to_csv(p/'bare_soil_ablation_summary.csv',index=False,encoding='utf-8-sig');fold.to_csv(p/'bare_soil_ablation_folds.csv',index=False,encoding='utf-8-sig');print(summary.to_string(index=False),flush=True)

