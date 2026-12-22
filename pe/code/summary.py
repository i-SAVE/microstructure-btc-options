"""Audit calibration/held-out split and summarize simulation including sampling error."""
import numpy as np,pandas as pd,math,hashlib,json
from pathlib import Path
D=Path('results')
def interval(y):
    n=len(y);p=y.mean();z=1.959963984540054;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [int(y.sum()),p*100,100*math.sqrt(p*(1-p)/n),100*(mid-half),100*(mid+half)]
f=D/'calibration_train.csv';coef=json.loads((D/'frozen.json').read_text())
assert hashlib.sha256(f.read_bytes()).hexdigest()==coef['sha256']
t=pd.read_csv(f);assert len(t)==2640 and t.seed.nunique()==2640
for ratio,y,x in [('M0C','t0','q0'),('M1C','t1','qr')]:
    scores=(t[y]/t[x]).values.reshape(11,240)
    assert np.isclose(np.sort(scores,axis=1)[:,228].max(),coef[ratio])
seen=set(t.seed)
rows=[];power=[]
for tag,expect in [('continuous',1920),('discrete',720),('stress',240)]:
    z=pd.read_csv(D/(tag+'.csv'))
    assert len(z)==expect and not seen.intersection(z.seed) and z.seed.nunique()==expect
    seen.update(z.seed)
    for (r,w,n,L),g in z.groupby(['rho','omega','n','L'],sort=False):
        for name in ['M0','M1','M1R','M0C','M1C']:
            if tag=='discrete' and name=='M1':continue # old M1 has degenerate scales, not a valid interval
            ok=g[name];assert len(ok)==(120 if tag=='stress' else 240)
            score=g['t0' if name.startswith('M0') else 't1']
            crit=g[{'M0':'q0','M0C':'q0','M1':'q1','M1R':'qr','M1C':'qr'}[name]]*coef.get(name,1.)
            assert np.array_equal(ok,(score<=crit).astype(int))
            rows.append([tag,r,w,n,L,name,len(g),*interval(ok),crit.median(),g.unsupported.mean(),g.zero_rep_F.sum()])
            if tag=='discrete':
                for k in (.01,.05):
                    a=g[name+'_'+str(k)+'_good'];b=g[name+'_'+str(k)+'_bad']
                    assert np.all(a+b<=1)
                    power.append([r,k,name,len(g),int(a.sum()),int(b.sum()),100*a.mean(),100*b.mean(),100*(1-a.mean()-b.mean())])
assert len(seen)==5520
q=pd.DataFrame(rows,columns='design rho omega n L method n_sims count cover_pct se_pp wilson_lo wilson_hi median_q mean_unsupported_F zero_rep_F'.split())
q.to_csv(D/'coverage_v5.csv',index=False)
print(q.pivot(index=['design','rho','omega','n','L'],columns='method',values='cover_pct').round(2).to_string())
z=pd.DataFrame(power,columns='rho k method n_sims good bad good_pct bad_pct stay_pct'.split())
z.to_csv(D/'constrained_power.csv',index=False);print(z.to_string(index=False))
