"""Numerical audit independent of the C++ Bartlett and maximization implementation."""
import numpy as np
from simulation import one,generate,make_case
from calibration_sim import run_series,stationary_idx,max_over_kappa
from engine import analyze,truth_score,upper
# Original FFT implementation, first three continuous calibration series from distinct designs.
for r,t,seed in [(0,1,10500000),(.9,1,10530000),(.9,1.8,10570000)]:
    legacy=run_series(336,make_case(False),r,t,.995,12,399,.05,np.random.default_rng(seed))
    y=one(r,t,False,seed)[0]
    for i in [0,1]:
        stat,q=legacy['M'+str(i)]
        assert np.isclose(q,y['q'+str(i)],atol=1.e-8,rtol=1.e-8) and bool(y['t'+str(i)]<=y['q'+str(i)])==stat
    print(seed,legacy['M0'][1],legacy['M1'][1],'legacy comparison OK',flush=True)
rng=np.random.default_rng(535);par=make_case(True)
n=180;B=99;L=12
X,true=generate(n,par,.75,1,rng,True)
X[0,2]=0.;X[1,2]=0.;X[1,2,12]=1.;X[2]=X[5]
X[4]=X[5];X[4,:2,11]*=2
d=analyze(X,np.ones(n),np.arange(n),par['base'],B,L,np.random.default_rng(10))
u,f=upper(d,1,d['q'][1],.01,1)
assert f[0]==f[1]==1 and np.isposinf(u[[2,4,5]]).all() and np.isfinite(d['mx']).all()
# Explicit products at positive/negative lags, including replicate/sample mixture.
def variance(series):
    a=series@series.T
    for lag in range(1,L+1):
        m=series[:,lag:]@series[:,:-lag].T
        a+=(1-lag/(L+1))*(m+m.T)
    return a/(n*n)
def scores(z):
    C,S,F=z.mean(2).T; R=np.sqrt(S)
    dc=z[:,0]-C[:,None];dr=(z[:,1]-S[:,None])/(2*R[:,None]);df=z[:,2]-F[:,None]
    p,q=np.where(d['ok']);q=np.array(par['base'])[q]
    a=dc[p]-dc[q];b=dr[p]-dr[q]
    v=np.array([variance(np.array([x,y])) for x,y in zip(a,b)])
    return C[p]-C[q],R[p]-R[q],F[d['okf']],v,np.diag(variance(df[d['okf']]))
old=scores(X)
idx=stationary_idx(n,B,L,np.random.default_rng(10))
err=[]
for i in [0,1,2,20,61,97]:
    new=scores(X[:,:,idx[i]])
    cv=.8*new[3]+.2*old[3];sf=np.sqrt(.8*new[4]+.2*old[4])
    v=max_over_kappa(old[0]-new[0],old[1]-new[1],cv[:,0,0],cv[:,0,1],cv[:,1,1]).max()
    obs=max(v,0,((old[2]-new[2])/sf).max());err.append(abs(obs-d['mx'][i,1]))
assert max(err)<1e-8
print('zero, single hour, identical pair, one-hour pair, 6 independent Bartlett maxima OK',max(err))
# Gauge invariance when all monetary inputs are multiplied by 1000.
Y=X.copy();Y[:,0]*=1000;Y[:,1]*=1e6
other=analyze(Y,np.ones(n),np.arange(n),par['base'],B,L,np.random.default_rng(10))
assert np.array_equal(other['ok'],d['ok']) and np.max(np.abs(other['mx'][:,:2]-d['mx'][:,:2]))<1e-7
print('unit invariance of both revised scores OK')
