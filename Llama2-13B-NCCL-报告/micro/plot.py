"""在 Windows 上用 matplotlib 生成按协议分面的图，纵轴取对数。"""
import csv,sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
base=Path(sys.argv[1] if len(sys.argv)>1 else 'measured')
rows=list(csv.DictReader((base/'summary.csv').open(encoding='utf-8-sig')))
plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axes=plt.subplots(3,1,figsize=(12.2,9.3),sharex=True,sharey=True)
fig.subplots_adjust(top=.85,bottom=.12,left=.09,right=.96,hspace=.28)
fig.text(.05,.945,'四卡 AllReduce 耗时随消息大小的变化',weight='bold',fontsize=19,color='#172c42')
fig.text(.05,.900,'Llama 2 13B 通信负载   /   FP16   /   单次平均耗时（µs，对数轴）   /   三轮中位数和最小至最大范围',color='#47566b',fontsize=11)
for ax,p in zip(axes,['Simple','LL','LL128']):
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:g}'))
    ax.grid(visible=True,axis='y',which='both',lw=.55,alpha=.35)
    ax.tick_params(axis='both',which='both',length=0,pad=6)
    ax.text(0,1.02,p,transform=ax.transAxes,fontsize=12,fontweight='bold',color='#283d55')
    for name,color,marker,dx in [('Ring','#1266ad','o',-.065),('Tree','#d26915','s',.065),('Auto','#5c6072','^',0)]:
        rr=[x for x in rows if x['config']==('Auto' if name=='Auto' else name+'-'+p)]
        xx=[i+dx for i in range(13)]
        col=lambda key:[float(x[key]) for x in rr]
        ax.vlines(xx,col('min_us'),col('max_us'),color=color,lw=1.5,alpha=.65)
        ax.plot(xx,col('median_us'),color=color,marker=marker,ms=5,lw=1.5,ls='--' if name=='Auto' else '-',label=name)
    ax.set_xlim(-.32,12.32)
    ax.set_xticks(range(13),[x['size'].replace(' ','\n') for x in rr])
axes[0].legend(loc='lower right',bbox_to_anchor=(1,1),ncol=3,frameon=False)
fig.text(.05,.025,'共享 GPU  ·  各配置分时测量，竖线表示轮间波动。灰色虚线均为同一 Auto 基线，允许 NCCL 自选协议。',color='#47566b')
fig.savefig(base/'latency.png',dpi=154)

