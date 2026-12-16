"""在 Windows 本地依据实际 CSV 画图。"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
p=Path(__file__).parent/'run1'
with (p/'summary.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10.5})
fig,axes=plt.subplots(1,2,figsize=(12.8,5.8))
fig.subplots_adjust(left=.14,right=.92,top=.76,bottom=.21,wspace=.59)
fig.text(.04,.91,'Llama 2 13B   /   四卡模型内 AllReduce 耗时',size=18,color='#17324a',weight='bold')
fig.text(.04,.845,'每个通信点取四卡最长时长，再对 80 个点求均值（µs）。横线表示三次重放均值的范围，菱形表示中位数。',color='#40566a')
for ax,phase,title,lim in zip(axes,['Prefill','Decode'],['预填充   ·   4096 token   /   40 MiB','解码   ·   4095 + 1 token   /   10 KiB'],[10300,2850]):
    r=[x for x in rows if x['phase']==phase]
    ax.set_title(title,loc='left',fontsize=12,pad=12,weight='bold')
    ax.set_xlim(0,lim);ax.set_ylim(6.55,-.55)
    ax.set_yticks(range(7),[x['setting'].replace('-',' + ') for x in r])
    ax.tick_params(length=0,pad=7);ax.grid(axis='x',color='#dce2e9',lw=.7)
    ax.set_axisbelow(True)
    for s in ax.spines.values():s.set_visible(False)
    for i,x in enumerate(r):
        c='#626577' if i==0 else ('#226a9e' if i%2 else '#bb5c1d')
        a=[float(x['R%d_us'%k]) for k in (1,2,3)]
        ax.plot([min(a),max(a)],[i,i],color=c,lw=2)
        ax.scatter(a,[i]*3,c=c,s=24,zorder=3)
        med=float(x['median_mean_us'])
        ax.scatter([med],[i],marker='D',c=c,s=70,edgecolor='white',zorder=4)
        ax.text(lim*1.01,i,f'{med:,.1f}',ha='left',va='center',color=c)
fig.text(.04,.055,'共享 A100 × 4   ·   TP = 4    ·    FP16   ·   两图横轴独立   ·   含同步等待，不能换算端到端延迟',color='#40566a')
fig.savefig(p/'model.png',dpi=140)

