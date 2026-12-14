from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'ablation_input.csv'); out=Path(__file__).parent
xy=d[['utm_x_m','utm_y_m']].to_numpy(); full=['ndvi','impervious_surface_ratio','elevation_m','log_pop_density']; rows=[]; predictions=[]
for f in sorted(d.spatial_fold.unique()):
 test=d.spatial_fold.eq(f).to_numpy(); other=np.where(~test)[0]; dist=NearestNeighbors(n_neighbors=1).fit(xy[test]).kneighbors(xy[other])[0].ravel(); train=other[dist>=3000]; ti=np.where(test)[0]
 for name,features in [('四变量',full),('去除不透水面',[x for x in full if x!='impervious_surface_ratio'])]:
  model=RandomForestRegressor(n_estimators=100,min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=-1);model.fit(d.iloc[train][features],d.iloc[train].observed_LST);pred=model.predict(d.iloc[ti][features]);mae=mean_absolute_error(d.iloc[ti].observed_LST,pred);rows.append(dict(fold=int(f),model=name,n_train=len(train),n_test=len(ti),mae=mae));predictions.extend(zip(d.iloc[ti].grid_id,[int(f)]*len(ti),[name]*len(ti),d.iloc[ti].observed_LST,pred));print(f, name, round(mae,4),flush=True)
pd.DataFrame(rows).to_csv(out/'ablation_folds.csv',index=False,encoding='utf-8-sig');pred=pd.DataFrame(predictions,columns=['grid_id','fold','model','observed','predicted']);pred.to_csv(out/'ablation_oof.csv',index=False,encoding='utf-8-sig');pred['error']=(pred.observed-pred.predicted).abs();print(pred.groupby('model').error.mean().to_string(),flush=True)

