from pathlib import Path
import glob
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib.patches import Patch
root=Path(__file__).resolve().parent
source=glob.glob('C:/Users/Administrator/Downloads/xwechat_files/*/msg/file/2026-11/*/数科基础大作业/data/processed/shenzhen_utm500_grid.geojson')[0]
g=gpd.read_file(source).to_crs(32649);g['adcode']=g.adcode.astype(str)
results=pd.read_csv(Path(__file__).resolve().parents[4]/'urban_heat_modeling/real_data_advanced_analysis/final_four_variable_results/strict_rf_oof_predictions.csv',usecols=['grid_id','observed_LST','rf_residual_c'])
g=g.merge(results,on='grid_id',how='left'); d=g.dissolve(by='adcode')
names={'440303':'罗湖','440304':'福田','440305':'南山','440306':'宝安','440307':'龙岗（含大鹏）','440308':'盐田','440309':'龙华','440310':'坪山','440311':'光明'}
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei'];plt.rcParams['axes.unicode_minus']=False
for col,title,cb,cmap,norm,file in [('observed_LST','深圳地表温度：2023年6月2日','实测地表温度（℃）','YlOrRd',Normalize(vmin=float(g.observed_LST.min()),vmax=float(g.observed_LST.max())),'figure_07_分区地表温度地图.png'),('rf_residual_c','随机森林空间留出预测残差：2023年6月2日','实测减预测温度（℃）','RdBu_r',TwoSlopeNorm(vmin=-6,vcenter=0,vmax=6),'figure_08_分区预测残差地图.png')]:
 fig,ax=plt.subplots(figsize=(12,8),dpi=200);g.plot(ax=ax,color='#ededeb',edgecolor='none');g[g[col].notna()].plot(ax=ax,column=col,cmap=cmap,norm=norm,legend=False,edgecolor='none');fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,shrink=.65,label=cb);d.boundary.plot(ax=ax,color='#586f73',linewidth=.55)
 for code,row in d.iterrows():
  if code in names:
   q=row.geometry.representative_point();ax.text(q.x,q.y,names[code],ha='center',fontsize=8,weight='bold',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1))
 ax.set_axis_off();ax.set_aspect('equal');ax.set_title(title,loc='left',fontsize=18,fontweight='bold');ax.legend(handles=[Patch(color='#ededeb',label='无有效观测或未纳入模型')],loc='lower left');ax.annotate('N',(.96,.93),(.96,.83),xycoords='axes fraction',ha='center',arrowprops={'arrowstyle':'-|>'})
 fig.text(.5,.04,'500米网格；区界按网格行政代码拼合，仅供示意，原数据将大鹏新区归入龙岗区。\n'+('仅代表卫星过境时刻的地表温度；灰色不是低温。' if col=='observed_LST' else '正残差表示实测温度高于预测；严格空间留区及3公里缓冲，颜色在±6℃截断。'),ha='center',fontsize=9)
 fig.tight_layout(rect=(0,.09,1,.98));fig.savefig(root/'图表'/file,bbox_inches='tight');plt.close(fig)


