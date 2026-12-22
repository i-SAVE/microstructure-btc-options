"""Generate conditional paired block intervals on test steps and decision logs."""
from bounds import blocks
from pathlib import Path
import numpy as np,pandas as pd,json,sys
D=Path('results');D.mkdir(exist_ok=True)
pols=json.load(open('hourly/policies.json')); grid=pols['grid']
def score(x):
 n=x['n'].sum()
 c,s,f=x['stats'].sum(2).T/n
 return c,np.sqrt(s),f
def ci(arr):
 est=arr[0];lo,hi=np.percentile(arr[1:],[2.5,97.5])
 return [float(est),float(lo),float(hi)]
def spans(c,r,aa,ab,bb,q,valid):
 ranges=[]
 for j in np.flatnonzero(valid):
  a,b=c[j],r[j]
  roots=np.roots([b*b-q*q*bb[j],2*(a*b-q*q*ab[j]),a*a-q*q*aa[j]])
  cuts=sorted([0.,.20]+[float(v.real) for v in roots if abs(v.imag)<1e-12 and 0<v.real<.20])
  for l,h in zip(cuts,cuts[1:]):
   k=(l+h)/2
   if a+b*k+q*np.sqrt(aa[j]+2*ab[j]*k+bb[j]*k*k)<0:ranges.append((l,h))
 merge=[]
 for l,h in sorted(ranges):
  if merge and l<=merge[-1][1]:merge[-1][1]=max(h,merge[-1][1])
  else:merge.append([l,h])
 return merge
def best(c,r,f,k):
 s=np.where(f<=.1,c+k*r,np.inf)
 assert np.isfinite(s.min())
 return int(s.argmin())
dates=['0701','0715','0729','0812','0826','1007']
dec=[];qtab=[];cap=[];saved={};fsel=[]
for a in ['BTC','ETH']:
 tests=[]
 for date in dates:
  key=a+date;path=Path('bounds/'+key+'.npz')
  if not path.exists():raise FileNotFoundError(path)
  va=dict(np.load('hourly/'+key+'_val.npz'));te=dict(np.load('hourly/'+key+'_test.npz'));bnd=dict(np.load(path))
  b=int(bnd['base']);C,R,F=score(va);ct,rt,ft=score(te)
  assert np.allclose(C,bnd['C']) and np.allclose(R,bnd['R']) and np.allclose(F,bnd['F'])
  jlist=[b];tags=['base']
  for name in ['map','pw','M0','M1']:
   t='1' if name=='M1' else '0';q={'map':0,'pw':1.645,'M0':float(bnd['q0']),'M1':float(bnd['q1'])}[name]
   aa,ab,bb=bnd['V'+t][:,:,b-17];ubF=F+q*bnd['sf'+t]
   ok=ubF<=.1;cs=C-C[b];rs=R-R[b]
   if name in ['M0','M1']:
    rr=spans(cs,rs,aa,ab,bb,q,ok)
    # diagnostic AR(1) as the correlation of adjacent hourly per-step values
    lag=lambda x:np.corrcoef(x[:-1][np.diff(va['time'])==1],x[1:][np.diff(va['time'])==1])[0,1]
    qtab.append([a,date,name,b,q,F[b],ubF[b],ft[b],json.dumps(rr),sum(h-l for l,h in rr)/.2,lag(va['stats'][b,0]/va['n']),lag(va['stats'][b,1]/va['n'])])
   for k in [.01,.05,.20]:
    U=cs+k*rs+q*np.sqrt(aa+2*k*ab+k*k*bb)
    j=int(np.argmin(np.where(ok,U,np.inf))) if np.any(ok&(U<0)) else b
    if name in ['M0','M1']:assert (j!=b)==any(l<k<h or k==h==.2 for l,h in rr)
    delta=1000*(ct[j]-ct[b]+k*(rt[j]-rt[b]))
    dec.append([a,date,name,k,len(te['n']),te['n'].sum(),b,j,grid[j][0],j!=b,delta>0,delta,rt[j],1000*ct[j],ft[j],ft[j]>.1,F[j],ubF[j],ubF[j]<=.1,float(U[j])])
    tags.append(name+str(k));jlist.append(j)
  records=te['stats'][jlist]
  if a=='BTC':
   fact=[]
   for e,d in [(0,0),(1,0),(0,1),(1,1)]:
    ar=va['f'+str(e)][d*15:d*15+15];c,s,f=ar.sum(2).T/va['n'].sum()
    j=best(c,np.sqrt(s),f,.05)+15*d
    fsel.append([date,e,d,j,pols['factor'][j][1]['theta0' if d else 'theta']])
    fact.append(te['f'+str(e)][j]);tags.append(f'E{e}D{d}')
   records=np.concatenate((records,np.stack(fact)))
  tests.append((te,records))
 assert len(tests)==6
 for L in [12,6,24,48]:
  rng=np.random.default_rng(42);sumstat=0;total=0;e0=0;e1=0
  for te,records in tests:
   idx,_=blocks(te['time'],1999,L,rng)
   w=np.vstack((np.ones(len(te['n'])),np.stack([np.bincount(row,minlength=len(te['n'])) for row in idx])))
   total+=w@te['n'];sumstat+=w@records.reshape(-1,len(te['n'])).T
   if a=='BTC':e0+=w@te['e0'];e1+=w@te['e1']
  cost,sq,f=(sumstat.reshape(2000,-1,3)/total[:,None,None]).transpose(2,0,1)
  risk=np.sqrt(sq)
  for col,tag in enumerate(tags[1:13],1):
   k=float(tag[2:] if not tag.startswith('map') else tag[3:]);arr=(cost[:,col]-cost[:,0]+k*(risk[:,col]-risk[:,0]))*1000
   cap.append([a,tag,L,*ci(arr),f[0,col]])
  if a=='BTC':
   out={};contrasts=[np.sqrt(e1/total)-np.sqrt(e0/total)]
   for metric,Z in [('RMSE',risk),('cost',1000*cost)]:
    sub=Z[:,-4:]
    out[metric]=[ci(x) for x in sub.T]
    contrasts.extend([sub[:,1]-sub[:,0],sub[:,2]-sub[:,0],sub[:,3]-sub[:,1]-sub[:,2]+sub[:,0]])
   out['contrasts']=[ci(x) for x in contrasts]
   p=np.array([(1+(np.abs(x[1:]-x[0])>=abs(x[0])).sum())/len(x) for x in contrasts]);order=np.argsort(p)
   adj=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))[np.argsort(order)]
   out['p']=list(p);out['holm']=list(adj);saved[L]=out
def write(rows,cols,fn):
 df=pd.DataFrame(rows,columns=cols.split());df.to_csv(D/(fn+'.csv'),index=False);return df
x=write(dec,'asset window method k hours steps base rule family switch worse diff1000 rmse cost1000 fraction breach val_fraction upper_fraction upper_ok U','decisions')
q=write(qtab,'asset window method base q val_fraction upper_fraction test_fraction intervals fraction_range lag_cost lag_square','calibration')
write(cap,'asset rule L diff1000 lo hi share','pooled')
write(fsel,'window E D idx theta','factor_choices')
json.dump(saved,open(D/'factor.json','w'),indent=2)
print(x[(x.method=='map')&(x.k==.05)][['asset','window','steps','family','rmse','fraction','diff1000']].to_string(index=False))
print(x.groupby(['asset','k','method'])[['switch','worse','breach','upper_ok']].sum())
print(q[['asset','window','method','q','test_fraction','intervals']].to_string(index=False))
