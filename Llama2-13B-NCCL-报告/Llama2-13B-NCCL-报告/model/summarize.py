"""Validate each NCCL trace, report rank-local windows and aligned max rank windows."""
import csv,json,sys,re,statistics as st
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else 'run1')
configs=['Auto']+[a+'-'+p for p in ('Simple','LL','LL128') for a in ('Ring','Tree')]
report=[]; raw=[]; aligned=[]; warnings=[]; tokens=set()
def save(name,items):
    with (root/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader(); w.writerows(items)
for phase in ['Prefill','Decode']:
    for config in configs:
        key=phase+'-'+config
        if not (root/(key+'.done')).exists():
            if '--partial' in sys.argv: continue
            raise RuntimeError('Incomplete '+key)
        logs=list(root.glob(key+'-[0-9]*.trace'))
        records=[json.loads((root/f'{key}-rank{r}.json').read_text()) for r in range(4)]
        log=(root/(key+'.log')).read_text()
        assert 'done '+phase+' '+config in log
        for r,x in enumerate(records):
            assert (x['phase'],x['config'],x['rank'])==(phase,config,r)
            assert len(x['us'])==3 and all(len(row)==80 and min(row)>0 for row in x['us'])
            tokens.add(x['token'])
        text='\n'.join(l.read_text(errors='replace') for l in logs)
        warnings.extend([key+' '+ln for ln in text.splitlines() if 'NCCL WARN' in ln])
        choices=re.findall(r'AllReduce: (\d+) Bytes -> Algo (\w+) proto (\w+) channel\{Lo\.\.Hi\}=\{(\d+)\.\.(\d+)\}',text)
        assert len(choices)==320 and len(set(choices))==1,(key,len(choices),set(choices))
        m,a,p,lo,hi=choices[0]
        assert int(m)==(41943040 if phase=='Prefill' else 10240)
        assert all(x['bytes']==int(m) for x in records)
        actual=a.title()+'-'+('Simple' if p=='SIMPLE' else p)
        assert config in ('Auto',actual)
        channels=int(hi)-int(lo)+1
        repmeans=[]; norms=[]
        for rep in range(3):
            maxima=[]
            for j in range(80):
                vals=[x['us'][rep][j] for x in records]
                base=dict(phase=phase,setting=config,replay=rep+1,layer=j//2,projection='attn.o' if j%2==0 else 'mlp.down')
                for r,v in enumerate(vals):
                    raw.append(dict(**base,rank=r,elapsed_us=round(v,4)))
                maxima.append(max(vals))
                aligned.append(dict(**base,peak_rank=vals.index(max(vals)),max_us=round(max(vals),4),min_us=round(min(vals),4)))
            repmeans.append(st.mean(maxima))
            norms.extend(maxima)
        ref=re.search(r'max abs logit delta ([0-9.eE+-]+)',log)
        report.append(dict(phase=phase,setting=config,bytes=m,actual=actual,channels=channels,
              R1_us=round(repmeans[0],2),R2_us=round(repmeans[1],2),R3_us=round(repmeans[2],2),
              median_mean_us=round(st.median(repmeans),2),sum80_ms=round(st.median(repmeans)*.08,3),
              median_call_us=round(st.median(norms),2),top1=records[0]['token'],
              rank0_max_abs_logit_delta=float(ref[1]) if ref else 0,
              peak_torch_MiB=round(max(x['peak_mib'] for x in records),2)))
assert len(tokens)==1, tokens
save('summary.csv',report); save('rank_windows.csv',raw); save('collectives.csv',aligned)
(root/'warnings.txt').write_text('\n'.join(warnings)+'\n',encoding='utf8')
print(len(report),'conditions;',len(raw),'rank windows;',len(aligned),'calls;',len(warnings),'warning lines')
for x in report: print(*x.values())

