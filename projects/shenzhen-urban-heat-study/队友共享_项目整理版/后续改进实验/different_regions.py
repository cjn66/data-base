from pathlib import Path
import pandas as pd,numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error,r2_score
p=Path(__file__).resolve().parent;d=pd.read_csv(p/'model_input.csv');xy=d[['utm_x_m','utm_y_m']].to_numpy();y=d.observed_LST.to_numpy();X=['ndvi','impervious_surface_ratio','elevation_m','log_pop_density'];rows=[];foldrows=[]
for axis in ['utm_x_m','utm_y_m']:
 labels=pd.qcut(d[axis],5,labels=False,duplicates='drop').to_numpy();pred=np.full(len(d),np.nan)
 for fold in sorted(set(labels)):
  test=np.flatnonzero(labels==fold);others=np.flatnonzero(labels!=fold);dist=NearestNeighbors(n_neighbors=1).fit(xy[test]).kneighbors(xy[others])[0].ravel();train=others[dist>=3000]
  m=RandomForestRegressor(n_estimators=100,min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=-1);m.fit(d.iloc[train][X],y[train]);pred[test]=m.predict(d.iloc[test][X]);foldrows.append(dict(axis=axis,fold=int(fold+1),n_test=len(test),n_train=len(train),mae=mean_absolute_error(y[test],pred[test])));print(axis,fold+1,flush=True)
 rows.append(dict(axis=axis,n=len(d),mae=mean_absolute_error(y,pred),r2=r2_score(y,pred)))
pd.DataFrame(rows).to_csv(p/'alternative_partition_summary.csv',index=False,encoding='utf-8-sig');pd.DataFrame(foldrows).to_csv(p/'alternative_partition_folds.csv',index=False,encoding='utf-8-sig');print(pd.DataFrame(rows).to_string(index=False),flush=True)

