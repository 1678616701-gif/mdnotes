# coding: utf-8
"""Offline only. Refresh derived graphics and tables. Leave the editable report untouched."""
from pathlib import Path
import csv, math, json
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, colors, ticker, font_manager
from matplotlib.patches import FancyBboxPatch
root=Path(__file__).resolve().parents[1]
out=root/'analysis'
fig=root/'figures'
fig.mkdir(exist_ok=True)
def read(name):
    with (root/name).open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
M=read('micro/measured/summary.csv')
A=read('micro/measured/auto.csv')
P=read('micro/measured/paired.csv')
E=read('model/Auto选择复算.csv')
F=read('model/run1/summary.csv')
W=read('model/run1/collectives.csv')
R=read('model/run1/rank_windows.csv')
assert (len(M),len(A),len(P),len(E),len(F),len(W),len(R))==(91,13,39,13,14,3360,13440)
cfg=['Ring-Simple','Ring-LL','Ring-LL128','Tree-Simple','Tree-LL','Tree-LL128','Auto']
codes=['RS','RL','R128','TS','TL','T128','Auto']
short=dict(zip(cfg,codes))
sizes=[a['size'] for a in A]
md={(r['size'],r['config']):r for r in M}
t=np.array([[float(md[s,c]['median_us']) for c in cfg] for s in sizes])
phases=['Prefill','Decode']
fd={(r['phase'],r['setting']):r for r in F}
def windows(p,c):return [w for w in W if (w['phase'],w['setting'])==(p,c)]
def times(ws):return np.array([float(w['max_us']) for w in ws])
def n(x):return '%.2f'%float(x)
def pct(x):return '%+.2f%%'%x
tabs={}
def tab(key,head,rows):
    h=head.split('|')
    def line(a):
        assert len(a)==len(h)
        return '| '+' | '.join(map(str,a))+' |'
    tabs[key]='\n'.join([line(h),line([':---']+['---:']*(len(h)-1))]+[line(a) for a in rows])
def marked(row,j):
    return [('**'+n(v)+'**' if k==j else n(v)) for k,v in enumerate(row)]
tab('times','大小|'+'|'.join(codes),[[s]+marked(row,np.argmin(row[:6])) for s,row in zip(sizes,t)])
tab('bw','大小|'+'|'.join(codes),[[s]+[n(md[s,c]['busbw_GBs']) for c in cfg] for s in sizes])
tab('resources','大小|'+'|'.join(codes),[[s]+[md[s,c]['channels']+' × '+md[s,c]['warps'] for c in cfg] for s in sizes])
tab('size','活动 token 数|元素数 / 卡|字节数 / 卡|消息|Ring 发送量 / 卡（B）',[[2**i,5120*2**i,10240*2**i,s,15360*2**i] for i,s in enumerate(sizes)])
tab('auto','消息|Auto 选择|通道 × warp|Auto µs|手动最低|最低 µs|相对最低|同配置手动 µs|相对同配置',[[a['size'],short[a['auto_actual']],e['实际Channel']+' × '+e['实际warp'],n(a['auto_us']),short[a['fastest_manual']],n(a['manual_us']),pct(float(a['gap_pct'])),n(e['同一组合手动实测中位us']),pct(float(a['auto_vs_same_manual_pct']))] for a,e in zip(A,E)])
lat=[28.8,10.2,25.4,32.4,10.4,21.5]
bw=[160,58.5,147.2,110.4,29.1,85.9]
# NCCL v2.30.7-1 tuning.cc, treeCorrectionFactor at indices 7..19
corr=[[1.]*13]*3+[[.8,.7,.6,.6,.5,.5,.5,.5,.6,.7,.8,.7,.7],[.7,.7,.7,.6,.5,.4,.4,.5,.6,.7,.8,.9,1.],[.8,.8,.7,.6,.6,.6,.6,.6,.6,.8,.9,.9,.9]]
est=[]
for i,e in enumerate(E):
    row=[lat[j]+int(e['字节数'])/(1000*bw[j]*corr[j][i]) for j in range(6)]
    assert max(abs(v-float(e[cfg[j]+' 预计us'])) for j,v in enumerate(row))<.00051
    assert cfg[np.argmin(row)]==e['日志实际选择']==A[i]['auto_actual']
    est.append(row)
tab('est','消息|RS|RL|R128|TS|TL|T128|预测 / 日志',[[s]+[('**%.3f**' if j==np.argmin(row) else '%.3f')%v for j,v in enumerate(row)]+[short[E[i]['模型最低']]+' / '+short[E[i]['日志实际选择']]] for i,(s,row) in enumerate(zip(sizes,est))])
tab('paired','消息|Simple|LL|LL128',[[s]+[pct(float(v['median_reduction_pct']))+' · '+v['tree_faster_rounds']+'/3' for v in P if v['size']==s] for s in sizes])
rows=[]
for p in phases:
    data=[]
    for c in cfg:
        r=fd[p,c]
        w=windows(p,c)
        a=times(w)
        assert len(a)==240
        means=[np.mean(times([x for x in w if x['replay']==str(k)])) for k in [1,2,3]]
        assert abs(np.median(means)-float(r['median_mean_us']))<.006
        data.append([short[c],short[r['actual']],r['channels']]+[n(r[f]) for f in ['R1_us','R2_us','R3_us','median_mean_us','median_call_us']]+['%.3f'%float(r['sum80_ms'])])
        rows.append([p+' '+short[c]]+[n(np.median(times([v for v in w if v['projection']==k]))) for k in ('attn.o','mlp.down')]+[int(sum(a>1000)),n(a.max()),'%.1f%%'%(100*sum(sorted(a)[-12:])/sum(a)),' / '.join(str(Counter(v['peak_rank'] for v in w)[str(i)]) for i in range(4))])
    tab(p,'组别|实际|通道|重放 1|重放 2|重放 3|主指标 µs|单次中位 µs|80 次 ms',data)
tab('tail','阶段与组别|O 中位 µs|Down 中位 µs|>1 ms 数|最长 µs|最慢 5% 占时|最长所在 rank 0 / 1 / 2 / 3',rows)
(out/'tables.md').write_text('\n\n'.join('## '+k+'\n\n'+v for k,v in tabs.items())+'\n',encoding='utf8')

available={f.name for f in font_manager.fontManager.ttflist}
font=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei'] if f in available),'DejaVu Sans')
ink='#142E49'; blue='#1465A8'; jade='#008071'; amber='#B8561B'; grey='#617587'
plt.rcParams.update({'font.family':font,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c2cfd8','text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'axes.unicode_minus':False,'font.size':11,'axes.titleweight':'bold','axes.titlepad':12,'lines.linewidth':2.3})
def save(f,name):
    f.savefig(fig/(name+'.png'),dpi=170,bbox_inches='tight',pad_inches=.21,facecolor='white')
    plt.close(f)
xx=np.arange(13)
ticks=[s.replace(' ','\n') for s in sizes]
def base(ax):
    ax.set_xticks(xx,ticks);ax.set_xlim(-.3,12.3);ax.grid(axis='y',color='#e3ebf1');ax.set_axisbelow(True)
def log(ax):
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(ticker.FixedLocator([10,20,50,100,200,500,1000,2000,5000]))
    ax.yaxis.set_major_formatter(ticker.ScalarFormatter());ax.minorticks_off()
f,aa=plt.subplots(2,1,figsize=(12,8),constrained_layout=True)
for k,ax in enumerate(aa):
    for j,pr in enumerate(['Simple','LL','LL128']):
        ax.plot(xx,t[:,3*k+j],marker=['o','s','^'][j],label=pr,color=[blue,jade,amber][j])
    base(ax);log(ax);ax.set_ylim(50,8000)
    ax.set_title(('Ring','Tree')[k]+'    /    三轮时间中位数（μs，对数轴）',loc='left')
    ax.legend(ncol=3,frameon=False,loc='upper left')
save(f,'protocol')
f,ax=plt.subplots(figsize=(12,5.2))
rat=t/t[:,:6].min(axis=1)[:,None]
cmap=colors.LinearSegmentedColormap.from_list('gap',['#06796c','#c4eee3','#f6f8fb','#ffdeb0','#e9924b','#ad4127'])
ax.imshow(np.log2(rat.T),vmin=-.1,vmax=3.1,aspect='auto',cmap=cmap)
for i,row in enumerate(rat):
    for j,u in enumerate(row):
        ax.text(i,j,n(u),ha='center',va='center',color='white' if u<1.18 or u>6 else ink,fontsize=10,weight='bold' if u<=1 else 'normal')
ax.set_xticks(xx,ticks);ax.set_yticks(range(7),[c.replace('-',' + ') for c in cfg])
ax.set_title('各配置耗时 ÷ 同消息下手动最低耗时    /    绿色接近或优于 1，橙色表示更慢',loc='left')
ax.axhline(5.5,lw=2,color='white')
save(f,'relative')
f,aa=plt.subplots(2,1,figsize=(12,8.2),constrained_layout=True,gridspec_kw={'height_ratios':[1.45,1]})
ax=aa[0]
for j in range(6):
    ax.plot(xx,np.array(est)[:,j],'-' if j<3 else '--',color=[blue,jade,amber][j%3],label=cfg[j],lw=2)
ax.scatter(xx,np.min(est,axis=1),s=85,edgecolor=ink,facecolor='none',zorder=5,label='Auto 日志选择')
log(ax);base(ax);ax.set_ylim(8,1900);ax.legend(ncol=3,frameon=False,fontsize=10)
ax.set_title('代价模型预测（μs，对数轴）    /    圆圈标识日志中被选中的组合',loc='left')
ax=aa[1]
for j,key in enumerate(['gap_pct','auto_vs_same_manual_pct']):
    ax.bar(xx+[-.18,.18][j],[float(a[key]) for a in A],width=.34,color=[blue,amber][j],label=['相对手动最低','相对同配置手动'][j])
base(ax);ax.axhline(0,color=ink,lw=1)
ax.set_title('Auto 实测相对差异（%）    /    正值表示 Auto 耗时更长',loc='left')
ax.legend(frameon=False);ax.set_xlim(-.55,12.55)
save(f,'auto')
f,aa=plt.subplots(2,1,figsize=(12,7.5),constrained_layout=True)
for p,ax,best in zip(phases,aa,['Ring-LL128','Ring-LL']):
    for j,c in enumerate([best,'Auto']):
        ws=windows(p,c)
        vals=np.array([times([w for w in ws if int(w['layer'])==l]) for l in range(40)])
        ax.plot(range(40),np.median(vals,axis=1),color=[jade,amber][j],marker='o',ms=4,label=c)
    ax.set_title(p+'    /    各层 6 个窗口的中位数（μs）'+('，对数轴' if p=='Decode' else ''),loc='left')
    if p=='Decode':ax.set_yscale('log');ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.grid(axis='y',color='#e3ebf1');ax.set_xticks(list(range(0,40,3)));ax.set_xlim(-.6,39.6)
    ax.legend(frameon=False,ncol=2,bbox_to_anchor=(1,1.15),loc='upper right')
aa[1].set_xlabel('Transformer 层编号（从 0 开始）')
save(f,'layers')
f,aa=plt.subplots(1,2,figsize=(12,4.1),constrained_layout=True)
for ax,p,best in zip(aa,phases,['Ring-LL128','Ring-LL']):
    for j,c in enumerate([best,'Auto']):
        a=np.sort(times(windows(p,c)))
        ax.step(a,np.arange(1,241)*100/240,where='post',color=[jade,amber][j],label=c)
    ax.set_xscale('log');ax.set_ylim(0,102)
    ax.grid(color='#e3ebf1');ax.set_xlabel('窗口时长（μs，对数轴）');ax.set_title(p+'    /    240 个窗口的累计占比（%）',loc='left');ax.legend(loc='lower right',frameon=False)
save(f,'cdf')

f,ax=plt.subplots(figsize=(13,5.1))
ax.axis('off');ax.set_xlim(0,13);ax.set_ylim(0,5.1)
def box(x,y,w,a,b,color):
    ax.add_patch(FancyBboxPatch((x,y),w,1.04,boxstyle='round,pad=0.035,rounding_size=.1',fc=color+'0E',ec=color,lw=1.35))
    ax.text(x+w/2,y+.69,a,color=color,fontsize=12,ha='center',va='center',weight='bold')
    ax.text(x+w/2,y+.28,b,color=ink,fontsize=10,ha='center',va='center')
def arrow(x,y,end):
    ax.annotate('',(end,y),(x,y),arrowprops={'arrowstyle':'->','color':grey,'lw':1.6})
for i,y in enumerate([3.3,.85]):
    title=['01     Attention 分支','02     MLP 分支'][i]
    ax.text(.12,y+1.31,title,fontsize=14,weight='bold')
    for x,w,a,b,col in [(.12,2.01,'输入与归一化','[N, 5120]',ink),(2.6,2.8,['Q / K / V 与注意力','Gate / Up 与门控'][i],['每卡 10 个头','每卡 3456 维'][i],blue),(5.9,2.18,['O 投影','Down 投影'][i],'部分和 [N, 5120]',blue),(8.6,2.14,'AllReduce','SUM · FP16',amber),(11.22,1.62,'加残差','[N, 5120]',jade)]:box(x,y,w,a,b,col)
    for x,end in [(2.2,2.54),(5.46,5.84),(8.14,8.54),(10.8,11.16)]:arrow(x,y+.52,end)
ax.text(.1,.15,'第一条分支的输出进入第二条分支。每层 2 次求和，40 层共 80 次。橙色框为 CUDA Event 的计时范围。',fontsize=12,color=grey)
save(f,'tp')
print('All tables and figures validated.')

