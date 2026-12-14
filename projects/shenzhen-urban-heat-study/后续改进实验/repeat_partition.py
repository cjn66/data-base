from pathlib import Path
import numpy as np,pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error,r2_score
p=Path(__file__).resolve().parent
source=Path(p/'model_input.csv')
d=pd.read_csv(source); X=['ndvi','impervious_surface_ratio','elevation_m','log_pop_density'];xy=d[['utm_x_m','utm_y_m']].to_numpy();y=d.observed_LST.to_numpy(); rows=[];foldrows=[]
for seed in [20261130,20261201,20261202]:
 labels=KMeans(n_clusters=5,n_init=20,random_state=seed).fit_predict(xy)
 for fold in range(5):
  test=np.flatnonzero(labels==fold); others=np.flatnonzero(labels!=fold); distances=NearestNeighbors(n_neighbors=1).fit(xy[test]).kneighbors(xy[others])[0].ravel();train=others[distances>=3000]
  m=RandomForestRegressor(n_estimators=100,min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=-1);m.fit(d.iloc[train][X],y[train]);pred=m.predict(d.iloc[test][X]); foldrows.append(dict(seed=seed,fold=fold+1,n_test=len(test),n_train=len(train),mae=mean_absolute_error(y[test],pred),r2=r2_score(y[test],pred)));rows.extend(zip([seed]*len(test),test,y[test],pred))
 print('complete',seed,flush=True)
pred=pd.DataFrame(rows,columns=['seed','row_id','observed','predicted']);pred['abs_error']=(pred.observed-pred.predicted).abs(); s=pred.groupby('seed').apply(lambda z: pd.Series({'mae':z.abs_error.mean(),'r2':r2_score(z.observed,z.predicted)}),include_groups=False).reset_index();s.to_csv(p/'repeat_partition_summary.csv',index=False,encoding='utf-8-sig');pd.DataFrame(foldrows).to_csv(p/'repeat_partition_folds.csv',index=False,encoding='utf-8-sig'); print(s.to_string(index=False),flush=True)

