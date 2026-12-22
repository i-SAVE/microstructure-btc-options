"""Simultaneous upper confidence bounds. Segments never resampled across gaps."""
from pathlib import Path
import numpy as np,ctypes as ct,time,sys,json
from calibration_sim import max_over_kappa,stationary_idx
root=Path('bounds');root.mkdir(exist_ok=True)
def blocks(times,B,L,rng):
 segs=np.split(np.arange(len(times)),np.flatnonzero(np.diff(times)!=1)+1)
 idx=np.column_stack([v[stationary_idx(len(v),B,L,rng)] for v in segs])
 return idx.astype(np.int32), np.array([s[-1]+1 for s in segs],np.int32)
def pooled(w,ns,X):
 K=len(X)
 means=((w@X.reshape(K*3,-1).T)/(w@ns)[:,None]).reshape(-1,K,3).transpose(0,2,1).copy()
 means[:,1,:]=np.sqrt(means[:,1,:])
 return means
def study(key,B=1999,L=12,seed=42):
 d=np.load('hourly/'+key+'_val.npz');times=d['time'];N=d['n'].astype(float);X=np.ascontiguousarray(d['stats']);J=len(X);n=len(times)
 idx,ends=blocks(times,B,L,np.random.default_rng(seed));I=np.vstack((np.arange(n,dtype='i'),idx))
 w=np.stack([np.bincount(a,minlength=n) for a in I]).astype(float)
 m=pooled(w,N,X);C,R,F=m[0];bs=np.arange(17,31); nb=len(bs)
 assert np.all(R>0) and m.flags.c_contiguous
 base=bs[np.argmin(np.where(F<=.10,C+.05*R,np.inf)[bs])]
 assert F[base]<=.10
 # M0: empirical covariance over the bootstrap cloud
 seF=m[1:,2].std(0,ddof=1);sf0=np.sqrt(seF**2+1e-20)
 t0=np.maximum(0,((F-m[1:,2])/sf0).max(1));V0=np.empty((3,J,nb))
 for h,b in enumerate(bs):
  dc=m[1:,0]-m[1:,0,b,None]; dr=m[1:,1]-m[1:,1,b,None]
  aa=dc.var(0,ddof=1)+1e-20;bb=dr.var(0,ddof=1)+1e-20
  ab=((dc-dc.mean(0))*(dr-dr.mean(0))).sum(0)/(B-1)
  V0[:,:,h]=np.array([aa,ab,bb]);t0=np.maximum(t0,max_over_kappa((C-C[b])-dc,(R-R[b])-dr,aa,ab,bb).max(1))
 # M1: own Bartlett se for every replicate including the identity sample
 V1=np.empty_like(V0);sf1=np.empty_like(sf0);t1=np.zeros(B)
 func=ct.CDLL('./hac.so').compute;func.restype=None
 arr=[ends,I,N,X,m,V1,sf1,t1]
 assert all(a.flags.c_contiguous for a in arr)
 func(B,n,J,17,nb,L,len(ends),*[ct.c_void_p(a.ctypes.data) for a in arr],None)
 assert np.isfinite(t1).all()
 # Independent implementation with explicit lag products for identity + first two replicas
 def verify(r):
  ids=I[r];c,risk,f=m[r];W=N[ids].sum()
  z=(X[:,:,ids]-np.array([c,risk**2,f]).T[:,:,None]*N[ids])/W
  z[:,1]/=2*risk[:,None]
  def hac(x,y):
   out=(x*y).sum(-1)
   left=0
   for right in ends:
    for l in range(1,min(right-left,L+1)):
     out+=(1-l/(L+1))*((x[...,left+l:right]*y[...,left:right-l]).sum(-1)+(y[...,left+l:right]*x[...,left:right-l]).sum(-1))
    left=right
   return out
  fs=np.sqrt(np.maximum(0,hac(z[:,2],z[:,2]))+1e-20);mx=max(0,((F-f)/fs).max())
  if not r:assert np.allclose(sf1,fs,atol=1e-12)
  for i,b in enumerate(bs):
   x=z[:,0]-z[b,0];y=z[:,1]-z[b,1]
   a=hac(x,x)+1e-20;g=hac(x,y);h=hac(y,y)+1e-20
   if not r:assert np.allclose(V1[:,:,i],[a,g,h],atol=1e-12)
   mx=max(mx,max_over_kappa((C-C[b])-(c-c[b]),(R-R[b])-(risk-risk[b]),a,g,h).max())
  if r:assert np.isclose(t1[r-1],mx,rtol=1e-5,atol=1e-7),(mx,t1[r-1])
 if key=='BTC0701':
  for r in range(3):verify(r)
 q0,q1=np.quantile(t0,.95),np.quantile(t1,.95)
 print(key,'base',base,'q',q0,q1,'t1',np.quantile(t1,[.5,.9,.99]),'Fbase',F[base],flush=True)
 np.savez(root/(key+'.npz'),C=C,R=R,F=F,V0=V0,V1=V1,sf0=sf0,sf1=sf1,t0=t0,t1=t1,q0=q0,q1=q1,base=base)
if __name__=='__main__':
 for a in ['BTC','ETH']:
  for date in ['0701','0715','0729','0812','0826','1007']:
   key=a+date
   if (root/(key+'.npz')).exists():raise FileExistsError(key+' requires a fresh bounds directory')
   start=time.time()
   while not Path('hourly/'+key+'_test.npz').exists():
    if time.time()-start>1200:raise RuntimeError('No inputs for '+key)
    time.sleep(2)
   t=time.time();study(key);print('elapsed',time.time()-t,flush=True)
