"""Exploratory held-out controls after the primary experiment. No refitting of multipliers."""
import sys,math,time,hashlib
import numpy as np,pandas as pd,json
from pathlib import Path
from scipy.special import ndtri
from simulation import make_params,generate,make_case,analyze,upper,truth_score
D=Path('results')
coef=json.loads((D/'frozen.json').read_text())
assert hashlib.sha256((D/'calibration_train.csv').read_bytes()).hexdigest()==coef['sha256']
def run(tag='large',ns=120):
    rows=[];beg=time.monotonic()
    large=tag=='large'
    for g,r in enumerate([.9] if large else [0.,.75,.9]):
        par=make_case(True)
        if large:
            p=make_params(380,tuple(np.linspace(80,155,14).round().astype(int).tolist()))
            p['a']=np.interp(np.linspace(0,1,380),np.linspace(0,1,16),par['a'])
            par=p
        else:
            par['R'][3]-=4.
        for i in range(ns):
            seed=(66500000 if large else 55500000)+10000*g+i
            rng=np.random.default_rng(seed)
            X,true=generate(336,par,r,1.,rng,True)
            d=analyze(X,np.ones(336),np.arange(336),par['base'],399,12,rng)
            q0,qr,_=d['q']
            row=dict(seed=seed,rho=r,K=par['K'],nb=len(par['base']),q0=q0,qr=qr,t0=truth_score(d,true,0),t1=truth_score(d,true,1),unsupported=int(sum(~d['okf'])))
            assert np.isfinite(list(row.values())).all()
            for name,j,q in [('M0s',0,q0),('M1R',1,qr),('M0C',0,q0*coef['M0C']),('M1C',1,qr*coef['M1C'])]:
                row[name]=int(row['t'+str(j)]<=q)
                if not large:
                    b=5
                    for k in [.01,.05]:
                        delta=true[0]-true[0][b]+k*(true[1]-true[1][b])
                        feasible=(delta<0)&(true[2]<=.10)
                        assert feasible[3]
                        u,h=upper(d,j,q,k,1)
                        pick=(u<0)&(h<=.10)
                        w=np.argmin(np.where(pick,u,np.inf)) if np.any(pick) else b
                        row[name+'_'+str(k)+'_good']=int(w!=b and feasible[w])
                        row[name+'_'+str(k)+'_bad']=int(w!=b and not feasible[w])
                        row[name+'_'+str(k)+'_target']=int(w==3)
            rows.append(row)
            if i in (0,4,14,29,59,89,119,239):
                print(tag,r,i+1,time.monotonic()-beg,flush=True)
    z=pd.DataFrame(rows)
    z.to_csv(D/(tag+'.csv'),index=False)
    print(z.groupby('rho')[[c for c in z.columns if c.startswith('M')]].sum().T.to_string())
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
