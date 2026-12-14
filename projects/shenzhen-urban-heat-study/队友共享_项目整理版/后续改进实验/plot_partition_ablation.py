from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'分区消融_汇总.csv')
plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(8,4.7)); x=range(2)
ax.bar([i-.18 for i in x],d['without'],.36,label='不加入建成区比例',color='#8393a1');ax.bar([i+.18 for i in x],d['with'],.36,label='加入建成区比例',color='#dc704d')
for i,r in d.iterrows():
 ax.text(i-.18,r['without']+.015,f"{r['without']:.3f}",ha='center');ax.text(i+.18,r['with']+.015,f"{r['with']:.3f}",ha='center');ax.text(i,1.8,f"误差下降 {r['improvement_pct']:.1f}%",ha='center',fontsize=11)
ax.set_xticks(list(x),['东西方向分区','南北方向分区']);ax.set_ylim(0,2);ax.set_ylabel('折外平均绝对误差（℃）');ax.set_title('不同空间划分下建成区比例的预测增益');ax.legend(frameon=False,loc='upper right');fig.text(.11,.01,'2023-06-02，7,125 网格，五折，3 km 缓冲，100 棵树。',fontsize=9);fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(p/'建成区增量_不同空间划分.png',dpi=200);plt.close(fig)
