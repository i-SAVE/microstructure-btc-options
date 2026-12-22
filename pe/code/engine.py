from pathlib import Path
import numpy as np,ctypes as ct
from bounds import blocks,pooled
from calibration_sim import max_over_kappa
lib=ct.CDLL(str(Path(__file__).with_name('regular.so').resolve()))
lib.compute.restype=None
lib.compute.argtypes=[ct.c_int]*6+[ct.c_void_p]*16

def analyze(X,N,times,bs,B,L,rng,minimum=5):
    idx,ends=blocks(times,B,L,rng)
    J=len(X);nb=len(bs);n=len(N)
    I=np.vstack([np.arange(n,dtype='i'),idx]);N=np.asarray(N,'d',order='C');X=np.asarray(X,'d',order='C')
    bs=np.ascontiguousarray(bs,dtype='i')
    w=np.zeros((B+1,n))
    # counts with no auxiliary resampling and no repeats discarded
    for i,ii in enumerate(I):w[i]=np.bincount(ii,minlength=n)
    m=pooled(w,N,X);C,R,F=m[0]
    assert np.all(m[:,1]>0)
    # Minimum support gate for the sample. Replicates never choose the gate.
    act=np.asarray(((X[:,2]>0).sum(1)>=minimum)&((X[:,2]<N).sum(1)>=minimum),dtype='B')
    dif=np.empty((J,nb),'B');v0=np.empty((3,J,nb))
    sf0=m[1:,2].std(0,ddof=1)
    for i,b in enumerate(bs):
        dif[:,i]=((X[:,:2]!=X[b,:2]).sum(2)>=minimum).all(1)
        u=m[1:,:2]-m[1:,:2,b,None]
        u-=u.mean(0)
        v0[0,:,i],v0[2,:,i]=np.einsum('ijk,ijk->jk',u,u)/(B-1)
        v0[1,:,i]=np.einsum('ij,ij->j',u[:,0],u[:,1])/(B-1)
    V=np.zeros_like(v0);sf=np.zeros_like(sf0);mx=np.empty((B,3));ok=np.zeros_like(dif);okf=np.zeros_like(act);zeros=np.zeros(2,dtype='i')
    arr=[bs,ends,I,N,X,m,v0,sf0,act,dif,V,sf,mx,ok,okf,zeros]
    assert all(v.flags.c_contiguous for v in arr)
    lib.compute(B,n,J,nb,L,len(ends),*[ct.c_void_p(v.ctypes.data) for v in arr])
    assert np.isfinite(mx).all()
    return dict(C=C,R=R,F=F,bs=bs,ok=ok.astype(bool),okf=okf.astype(bool),V0=v0,sf0=sf0,V1=V,sf1=sf,mx=mx,q=np.quantile(mx,.95,axis=0),zeros=zeros)
def truth_score(d,true,i):
    c,r,f=true;bs=d['bs'];u=c-d['C'];v=r-d['R']
    pairs=d['ok'];good=d['okf']
    a,g,h=d['V'+str(i)][:,pairs]
    pair=max_over_kappa((u[:,None]-u[bs])[pairs],(v[:,None]-v[bs])[pairs],a,g,h)
    share=(f[good]-d['F'][good])/d['sf'+str(i)][good]
    return max(0.,pair.max(initial=0.),share.max(initial=0.))
def upper(d,idx,q,k,l):
    b=d['bs'][l];C,R,F=d['C'],d['R'],d['F']
    a,g,h=d['V'+str(idx)][:,:,l]
    se=np.sqrt(np.maximum(0,a+k*(2*g+k*h)))
    u=np.where(d['ok'][:,l],C-C[b]+k*(R-R[b])+q*se,np.inf)
    f=np.where(d['okf'],np.minimum(1,F+q*d['sf'+str(idx)]),1.)
    return u,f
