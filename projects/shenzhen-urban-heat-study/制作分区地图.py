import glob
from pathlib import Path
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
root=Path(__file__).resolve().parent
source=glob.glob('C:/Users/Administrator/Downloads/xwechat_files/*/msg/file/2026-11/*/数科基础大作业/data/processed/shenzhen_utm500_grid.geojson')[0]
g=gpd.read_file(source).to_crs(32649)
a=pd.read_csv(root/'两日期异常热区/paired_two_date_anomalous_heat_grids.csv')
g=g.merge(a[['grid_id','anomaly_class']],on='grid_id',how='left')
names={'440303':'罗湖区','440304':'福田区','440305':'南山区','440306':'宝安区','440307':'龙岗区（含大鹏新区）','440308':'盐田区','440309':'龙华区','440310':'坪山区','440311':'光明区','440343':'大鹏新区'}
g['adcode']=g.adcode.astype(str)
print(g.groupby('adcode').size().to_dict())
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']; plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(12,8),dpi=220)
g.plot(ax=ax,color='#eeeeea',edgecolor='none')
for label,color in [('两景均非异常偏热','#cad8d7'),('仅一景异常偏热','#f3b56b'),('两景均异常偏热','#bd3f38')]:
 g[g.anomaly_class==label].plot(ax=ax,color=color,edgecolor='none')
d=g.dissolve(by='adcode');d.boundary.plot(ax=ax,color='#667879',linewidth=.65)
for code,row in d.iterrows():
 if code in names:
  p=row.geometry.representative_point(); ax.text(p.x,p.y,names[code],fontsize=9,weight='bold',ha='center',color='#183c43',bbox=dict(facecolor='white',alpha=.78,edgecolor='none',pad=1.3))
ax.set_title('深圳市两日期异常偏热网格分布',loc='left',fontsize=19,fontweight='bold',pad=15)
ax.text(0,1.01,'2023年6月2日与7月12日  |  500米网格  |  空间分块模型残差',transform=ax.transAxes,fontsize=10,color='#52686c')
ax.legend(handles=[Patch(color='#bd3f38',label='两景均异常偏热（213）'),Patch(color='#f3b56b',label='仅一景异常偏热（740）'),Patch(color='#cad8d7',label='两景均非异常偏热（4,871）'),Patch(color='#eeeeea',label='未进入两景配对分析')],loc='lower left',frameon=True,fontsize=9)
ax.annotate('N',xy=(.94,.92),xytext=(.94,.82),xycoords='axes fraction',ha='center',fontweight='bold',arrowprops=dict(arrowstyle='-|>',color='#263f42'))
ax.set_axis_off(); ax.set_aspect('equal')
fig.text(.5,.04,'异常偏热：各日期实测地表温度减模型预测值，残差位于各自前10%。两景仅为初步线索。\n区界按网格行政区代码拼合，仅作示意；原数据将大鹏新区计入龙岗区。灰色表示未配对，不代表低温。',ha='center',fontsize=9,color='#52686c')
fig.tight_layout(rect=(0,.09,1,.96)); fig.savefig(root/'图表/figure_06_深圳分区异常偏热地图.png',bbox_inches='tight',facecolor='white')

