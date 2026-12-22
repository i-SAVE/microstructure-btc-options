"""Follow-up to the 120-run transfer experiment. No observations from that experiment enter either split.
Run from the root of the data package with single-thread numerical libraries.
"""
from pathlib import Path
import numpy as np,pandas as pd,os,json,time,math,hashlib
from concurrent.futures import ProcessPoolExecutor
from simulation import make_params,generate,make_case,analyze,upper,truth_score
D=Path('results')
def one(seed):
    p=make_params(380,tuple(np.linspace(80,155,14).round().astype(int).tolist()))
    p['a']=np.interp(np.linspace(0,1,380),np.linspace(0,1,16),make_case(True)['a'])
    rng=np.random.default_rng(seed)
    X,true=generate(336,p,.9,1.,rng,True)
    d=analyze(X,np.ones(336),np.arange(336),p['base'],399,12,rng)
    q0,qr,_=d['q']
    row=dict(seed=seed,rho=.90,K=380,nb=len(p['base']),q0=q0,qr=qr,t0=truth_score(d,true,0),t1=truth_score(d,true,1),unsupported=int(sum(~d['okf'])))
    assert np.isfinite(list(row.values())).all() and min(q0,qr)>0
    return row
def run():
    old=json.loads((D/'frozen.json').read_text())
    start=time.monotonic();n=240;rank=math.ceil(.95*(n+1))
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS','2'))) as pool:
        for tag,offset in [('cal',77500000),('check',88500000)]:
            out=[]
            if tag=='check':
                frozen=json.loads((D/'hd_frozen.json').read_text())
                assert hashlib.sha256((D/'hd_cal.csv').read_bytes()).hexdigest()==frozen['sha256']
            for row in pool.map(one,range(offset,offset+n)):
                out.append(row)
                if len(out)==2 or len(out)%20==0:print(tag,len(out),round(time.monotonic()-start,1),flush=True)
            z=pd.DataFrame(out)
            if tag=='cal':
                z.to_csv(D/'hd_cal.csv',index=False)
                cf=dict(rank=rank,n=n,sha256=hashlib.sha256((D/'hd_cal.csv').read_bytes()).hexdigest())
                for m,y,x in [('M0C','t0','q0'),('M1C','t1','qr')]:
                    cf[m+'_design']=float(np.sort(z[y]/z[x])[rank-1])
                    cf[m]=max(old[m],cf[m+'_design'])
                (D/'hd_frozen.json').write_text(json.dumps(cf,indent=2))
                print(cf,flush=True)
            else:
                for m,y,x in [('M0C','t0','q0'),('M1C','t1','qr')]:
                    z[m]=(z[y]<=old[m]*z[x]).astype(int)
                    z[m+'_HD']=(z[y]<=frozen[m]*z[x]).astype(int)
                    print(m,'raw, initial, augmented:',int(sum(z[y]<=z[x])),z[m].sum(),z[m+'_HD'].sum(),flush=True)
                z.to_csv(D/'hd_check.csv',index=False)
if __name__=='__main__':run()
