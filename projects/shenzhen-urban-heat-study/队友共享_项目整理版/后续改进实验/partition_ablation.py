from pathlib import Path
import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'model_input.csv'); xy=d[['utm_x_m','utm_y_m']].to_numpy(); y=d.observed_LST.to_numpy()
base=['ndvi','elevation_m','log_pop_density']; rows=[]; predictions=[]
for axis in ['utm_x_m','utm_y_m']:
 labels=pd.qcut(d[axis],5,labels=False,duplicates='drop').to_numpy()
 for fold in sorted(set(labels)):
  test=np.flatnonzero(labels==fold); others=np.flatnonzero(labels!=fold)
  dist=NearestNeighbors(n_neighbors=1).fit(xy[test]).kneighbors(xy[others])[0].ravel(); train=others[dist>=3000]
  for name, features in [('without',base),('with',base+['impervious_surface_ratio'])]:
   m=RandomForestRegressor(n_estimators=100,min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=-1)
   m.fit(d.iloc[train][features],y[train]); pred=m.predict(d.iloc[test][features])
   rows.append(dict(axis=axis,fold=int(fold+1),model=name,n_train=len(train),n_test=len(test),mae=mean_absolute_error(y[test],pred)))
   predictions.extend(dict(axis=axis,fold=int(fold+1),model=name,grid_index=int(i),observed=float(v),predicted=float(z)) for i,v,z in zip(test,y[test],pred))
  print(axis,fold+1,flush=True)
pd.DataFrame(rows).to_csv(p/'分区消融_逐折.csv',index=False,encoding='utf-8-sig')
a=pd.DataFrame(predictions); a.to_csv(p/'分区消融_折外预测.csv',index=False,encoding='utf-8-sig')
s=a.assign(error=(a.observed-a.predicted).abs()).groupby(['axis','model']).error.mean().unstack(); s['improvement_pct']=(s['without']-s['with'])/s['without']*100
s.to_csv(p/'分区消融_汇总.csv',encoding='utf-8-sig');print(s.to_string())
