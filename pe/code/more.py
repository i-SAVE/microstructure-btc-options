"""Check external experiments, replications and seeds. Executable with or without the high-dimensional follow-up."""
import math,hashlib,os,json
import pandas as pd,numpy as np
from pathlib import Path
D=Path('results')
seen=set()
def get(file,n):
    x=pd.read_csv(D/(file+'.csv'));assert len(x)==n==len(set(x.seed)) and not seen.intersection(x.seed)
    seen.update(x.seed)
    return x
for f,n in [('calibration_train',2640),('continuous',1920),('discrete',720),('stress',240)]:get(f,n)
old=json.loads((D/'frozen.json').read_text())
def stats(x):
    k=int(x.sum());n=len(x);p=k/n;z=1.959963984540054;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [n,k,100*p,100*(mid-half),100*(mid+half)]
cov=[];pw=[]
def audit(tag,z,coeff,higher=False):
    for rho,g in z.groupby('rho'):
        for name,y,x in [('M0C','t0','q0'),('M1C','t1','qr')]:
            m=name+('_HD' if higher else '')
            score=g[y]/g[x];q=coeff[name]
            assert ((score<=q).astype(int)==g[m]).all()
            cov.append([tag,rho,m,q,*stats(g[m])])
            if tag=='positive':
                for k in ('0.01','0.05'):
                    good,bad,target=[g[m+'_'+k+'_'+suffix] for suffix in ('good','bad','target')]
                    assert np.all((good+bad<=1)&(target<=good))
                    pw.append([rho,k,m,*stats(good),int(bad.sum()),int(target.sum())])
for f,n in [('large',120),('positive',720)]:audit(f,get(f,n),old)
if (D/'hd_check.csv').exists():
    train=get('hd_cal',240);test=get('hd_check',240)
    hd=json.loads((D/'hd_frozen.json').read_text())
    assert hd['sha256']==hashlib.sha256((D/'hd_cal.csv').read_bytes()).hexdigest()
    for name,y,x in [('M0C','t0','q0'),('M1C','t1','qr')]:
        assert np.isclose(hd[name],max(np.sort(train[y]/train[x])[228],old[name]))
    audit('hd_check',test,old);audit('hd_check',test,hd,True)
    assert len(seen)==6840
    # Extra conservatism can only remove candidates. Confirm by direct re-evaluation.
    if Path('regular').exists():
        from engine import upper
        files=list(sorted(Path('regular').glob('*.npz')));assert len(files)==12
        vals=[]
        for path in files:
            z=dict(np.load(path));b=int(np.load('bounds/'+path.name)['base'])
            for mode,name in enumerate(('M0C','M1C')):
                q=z['q'][mode]*hd[name]
                for k in (.01,.05,.2):
                    u,h=upper(z,mode,q,k,b-17)
                    n=int(sum((u<0)&(h<=.10)));assert n==0
                    vals.append([path.stem,name+'_HD',k,q,b,n,h[b],h[b]<=.10])
        pd.DataFrame(vals,columns='key method k q base n_admit upper_base base_certified'.split()).to_csv(D/'hd_decisions.csv',index=False)
else:assert len(seen)==6360
for data,cols,file in [(cov,'design rho method scale n covered percent wilson_lo wilson_hi','coverage_external'),(pw,'rho k method n good percent wilson_lo wilson_hi bad detected_target','power_external')]:
    df=pd.DataFrame(data,columns=cols.split());df.to_csv(D/(file+'.csv'),index=False); print(df.round(4).to_string(index=False))
print('Unique seeds',len(seen))
