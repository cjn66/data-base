from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
r=Path(__file__).resolve().parent
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'],'axes.unicode_minus':False,'font.size':11,'figure.facecolor':'white'})
d=pd.read_csv(r/'模型与验证/strict_buffered_spatial_summary.csv').set_index('model'); order=['ridge_linear_baseline','spline_additive','random_forest','hist_gradient_boosting']; names=['Ridge 线性回归','样条加性回归','随机森林','梯度提升']; fig,ax=plt.subplots(figsize=(10,5),dpi=200); y=list(range(4)); bars=ax.barh(y,[d.loc[x,'mae_c'] for x in order],color=['#a8bdc1','#79a3aa','#cf684c','#e7a65d'],height=.58); ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlabel('平均绝对误差 MAE（℃，越低越好）');ax.set_title('非线性模型在严格空间验证中误差更低',loc='left',fontsize=16,weight='bold');ax.set_xlim(0,2.15);ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for i,x in enumerate(order):ax.text(d.loc[x,'mae_c']+.03,i,f"{d.loc[x,'mae_c']:.3f}℃   R² {d.loc[x,'r2']:.3f}",va='center',fontsize=10)
fig.text(.08,.01,'2023-06-02，7,125个网格；连续空间留区，训练数据与测试区间隔3公里。',fontsize=9,color='#52686c');fig.tight_layout(rect=(0,.06,1,1));fig.savefig(r/'图表/figure_01_four_variable_strict_validation.png',bbox_inches='tight');plt.close(fig)
d=pd.read_csv(r/'两日期异常热区/anomalous_heat_landcover_numeric_profile.csv').set_index('anomaly_class');order=['两景均非异常偏热','仅一景异常偏热','两景均异常偏热']; fig,ax=plt.subplots(figsize=(9,5),dpi=200);vals=[100*d.loc[x,'mean_bare_soil_fraction'] for x in order]; bars=ax.barh(range(3),vals,color=['#a8bdc1','#e8ac65','#bd443c'],height=.56);ax.set_yticks(range(3),['两景均非异常（4,871）','仅一景异常（740）','两景均异常（213）']);ax.invert_yaxis();ax.set_xlabel('网格内平均裸地／稀疏植被比例（%）');ax.set_xlim(0,19);ax.set_title('两景异常偏热网格的平均裸地比例较高',loc='left',fontsize=15,weight='bold');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
for i,v in enumerate(vals):ax.text(v+.25,i,f'{v:.1f}%',va='center')
fig.text(.08,.015,'2023年6月、7月配对网格；分组是描述性比较，不能据此推断因果。',fontsize=9,color='#52686c');fig.tight_layout(rect=(0,.07,1,1));fig.savefig(r/'图表/figure_03_anomalous_heat_landcover_profile.png',bbox_inches='tight');plt.close(fig)
