"""用 Python 标准库核验并汇总 nccl-tests 2.22.0 -U 1 的日志。
python3 analyze.py measured
"""
from pathlib import Path
from statistics import median
from collections import defaultdict
import sys, csv, re, json

base = Path(sys.argv[1] if len(sys.argv)>1 else 'measured')
sizes = [10240 << i for i in range(13)]
configs = [a+'-'+p for p in ('Simple','LL','LL128') for a in ('Ring','Tree')] + ['Auto']
def label(m):
    return f'{m/1024:g} KiB' if m < 1048576 else f'{m/1048576:g} MiB'

def save(name, rows):
    with (base/name).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if not (base/'complete').is_file():
    raise SystemExit('没有完整结束标记。请看 progress.log 和最后一份日志。')
by=defaultdict(list)
trace=[]
warnings=[]
# 每个测量组之前的最后一个快照是实际准入时的快照。
snap={}
with (base/'load.csv').open() as f:
    for x in csv.DictReader(f,skipinitialspace=True):
        snap[x['group'],x['phase'],int(x['index'])]=x
for r in (1,2,3):
    for name in configs:
        tag=f'r{r}-{name}'
        path=base/(tag+'.log')
        body=path.read_text()
        assert 'nccl-library=23007' in body and 'Out of bounds values : 0 OK' in body, path
        assert 'warmup iters: 20 iters: 100' in body and 'nThread 1 nGpus 4' in body, path
        assert 'Collective test concluded' in body, path
        before=[snap[tag,'before',i] for i in range(4)]
        after=[snap[tag,'after',i] for i in range(4)]
        assert max(int(x['util_pct']) for x in before)<=80 and min(int(x['free_MiB']) for x in before)>=3072
        seen=[]
        for line in body.splitlines():
            if 'NCCL WARN' in line: warnings.append(tag+' '+line)
            c=line.split()
            if len(c)<5 or c[2:4]!=['half','sum']: continue
            m=int(c[0])
            assert int(c[1])*2==m and c[8]==c[12]=='0' and len(c)>=20, line
            seen.append(m)
            actual=c[14].title()+'-'+('Simple' if c[15]=='SIMPLE' else c[15])
            if name!='Auto': assert actual==name, (name,actual,path)
            # nccl-tests left = out-of-place, right = in-place.
            x=dict(round=r,config=name,size=label(m),bytes=m,tokens=m//10240,
                   inplace_us=float(c[9]),algbw_GBs=float(c[10]),busbw_GBs=float(c[11]),
                   outplace_us=float(c[5]),out_alg_GBs=float(c[6]),out_bus_GBs=float(c[7]),
                   actual=actual,channels=int(c[18]),warps=int(c[19]),wrong_in=int(c[12]),wrong_out=int(c[8]),
                   start=before[0]['time'],max_util_before=max(int(z['util_pct']) for z in before),
                   max_util_after=max(int(z['util_pct']) for z in after),log=path.name)
            assert x['inplace_us']>0
            assert abs(x['busbw_GBs'] - 1.5*m/x['inplace_us']/1000)<0.02, x
            trace.append(x)
            by[name,m].append(x)
        assert seen==sizes,path
save('all_measurements.csv',trace)
(base/'warnings.txt').write_text('\n'.join(warnings)+'\n',encoding='utf8')
summary=[]
comparisons=[]
pairs=[]
for m in sizes:
    t={}
    for name in configs:
        rows=by[name,m]
        vals=[x['inplace_us'] for x in rows]
        t[name]=median(vals)
        fields=lambda k: '/'.join(sorted({str(x[k]) for x in rows}))
        summary.append(dict(size=label(m),bytes=m,tokens=m//10240,config=name,actual=fields('actual'),
                            channels=fields('channels'),warps=fields('warps'),
                            r1_us=vals[0],r2_us=vals[1],r3_us=vals[2],median_us=t[name],min_us=min(vals),max_us=max(vals),
                            algbw_GBs=median(x['algbw_GBs'] for x in rows),
                            busbw_GBs=median(x['busbw_GBs'] for x in rows),
                            span_pct=round(100*(max(vals)-min(vals))/t[name],2)))
    best=min(configs[:-1],key=t.get)
    act='/'.join(sorted({x['actual'] for x in by['Auto',m]}))
    gap=lambda val,ref:round(100*(val/ref-1),2)
    comparisons.append(dict(size=label(m),bytes=m,fastest_manual=best,manual_us=t[best],
                           auto_actual=act,auto_us=t['Auto'],gap_pct=gap(t['Auto'],t[best]),
                           auto_vs_same_manual_pct=gap(t['Auto'],t[act]) if act in t else ''))
    for p in ('Simple','LL','LL128'):
        values=[100*(1-b['inplace_us']/a['inplace_us']) for a,b in zip(by['Ring-'+p,m],by['Tree-'+p,m])]
        pairs.append(dict(size=label(m),protocol=p,tree_reduction_r1_pct=round(values[0],2),
                         r2_pct=round(values[1],2),r3_pct=round(values[2],2),
                         median_reduction_pct=round(median(values),2),tree_faster_rounds=sum(v>0 for v in values)))
save('summary.csv',summary)
save('auto.csv',comparisons)
save('paired.csv',pairs)
print('Validated',len(trace),'rows;',len(warnings),'warning lines')
for m in [sizes[0],sizes[-1]]:
    print(label(m))
    for x in summary:
        if x['bytes']==m: print(x['config'],x['actual'],x['channels'],x['r1_us'],x['r2_us'],x['r3_us'],'median',x['median_us'])
print('Same choice in all rounds, by protocol:')
for p in ('Simple','LL','LL128'):
    print(p, [sum(x['tree_faster_rounds']==k and x['protocol']==p for x in pairs) for k in range(4)])
print('Auto')
for c in comparisons: print(*c.values())

