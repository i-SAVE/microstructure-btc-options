"""Independent calibration and validation of joint upper scores. No market data used."""
import numpy as np,csv,time,sys,json,math,hashlib
from pathlib import Path
from scipy.special import ndtri
from calibration_sim import make_params,truth,gen_series
from engine import analyze,truth_score,upper
D=Path('results');D.mkdir(exist_ok=True)
def generate(n,par,r,t,rng,rare):
    s,c,f=gen_series(n,par,r,t,.995,rng); true=truth(par)
    if rare:
        # The observations are discrete hourly fractions over 10 contracts.
        f=rng.binomial(10,f)/10
    X=np.ascontiguousarray(np.stack([c,s,f],axis=1))
    return X,true
def make_case(rare):
    par=make_params()
    if rare:
        prob=np.array([.00035,.001,.004,.012,.030,.060,.085,.12,.17,.22,.30,.40,.50,.60,.75,.9])
        par['a']=ndtri(prob)*np.sqrt(1+par['b']**2)
    return par
def one(r,t,rare,seed,n=336,L=12,B=399):
    rng=np.random.default_rng(seed);par=make_case(rare)
    X,true=generate(n,par,r,t,rng,rare)
    d=analyze(X,np.ones(n),np.arange(n),par['base'],B,L,rng)
    q0,qr,q1=d['q']
    row=dict(seed=seed,rho=r,omega=t,rare=int(rare),n=n,L=L,B=B,q0=q0,q1=q1,qr=qr,
             t0=truth_score(d,true,0),t1=truth_score(d,true,1),unsupported=int((~d['okf']).sum()),
             zero_rep_F=d['zeros'][0],zero_rep_D=d['zeros'][1])
    assert np.isfinite(list(row.values())).all() and min(q0,q1,qr)>0
    return row,d,true
def run(tag,ns,offset,scenarios,check=False):
    begin=time.monotonic();file=D/(tag+'.csv')
    if check:coef=json.loads((D/'frozen.json').read_text())
    with file.open('w') as f:
        writer=None
        for g,(r,t,rare,n,L) in enumerate(scenarios):
            for i in range(ns):
                row,d,true=one(r,t,rare,offset+g*10000+i,n,L)
                if check:
                    row.update(M0=int(row['t0']<=row['q0']),M1=int(row['t1']<=row['q1']),M1R=int(row['t1']<=row['qr']),M0C=int(row['t0']<=row['q0']*coef['M0C']),M1C=int(row['t1']<=row['qr']*coef['M1C']))
                    if rare:
                        b=d['bs'][1];assert b==5 and true[2][b]<.10
                        for k in [.01,.05]:
                            delta=true[0]-true[0][b]+k*(true[1]-true[1][b])
                            feasible=(delta<0)&(true[2]<=.10)
                            assert feasible.any()
                            for name,j,q in [('M0',0,row['q0']),('M1R',1,row['qr']),('M0C',0,row['q0']*coef['M0C']),('M1C',1,row['qr']*coef['M1C'])]:
                                u,freq=upper(d,j,q,k,1)
                                pick=(u<0)&(freq<=.10)
                                w=np.argmin(np.where(pick,u,np.inf)) if np.any(pick) else b
                                row[name+'_'+str(k)+'_good']=int(w!=b and feasible[w])
                                row[name+'_'+str(k)+'_bad']=int(w!=b and not feasible[w])
                if writer is None:writer=csv.DictWriter(f,fieldnames=row.keys());writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(tag,g+1,r,t,rare,ns,round(time.monotonic()-begin,2),flush=True)
def freeze(ns):
    f=D/'calibration_train.csv';a=np.genfromtxt(f,delimiter=',',names=True)
    rank=math.ceil(.95*(ns+1))
    groups=[a[g*ns:(g+1)*ns] for g in range(len(a)//ns)]
    co=dict(rank=rank,series_per_design=ns,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    for name,y,x in [('M0C','t0','q0'),('M1C','t1','qr')]:
        v=[float(np.sort(g[y]/g[x])[rank-1]) for g in groups]
        co[name+'_by_case']=v
        co[name]=max(1.,*v)
    (D/'frozen.json').write_text(json.dumps(co,indent=2))
    print(co,flush=True)
core=[(r,t,False,336,12) for t in (1.,1.8) for r in (0.,.3,.75,.9)]
rare=[(r,1.,True,336,12) for r in (0.,.75,.9)]
stress=[(.9,1.,False,336,36),(.9,1.,False,1000,12)]
if __name__=='__main__':
    prog=sys.argv[1]
    if prog=='calibrate':run('calibration_train',240,10500000,core+rare);freeze(240)
    if prog=='test':run('continuous',240,22500000,core,True)
    if prog=='trade':run('discrete',240,33500000,rare,True)
    if prog=='stress':run('stress',120,44500000,stress,True)
    if prog=='speed':
        t=time.time()
        for i in range(10):a=one(.3,1,False,100+i)[0]
        print(time.time()-t,a)
