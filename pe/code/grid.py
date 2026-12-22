"""Generate hourly sufficient statistics. Import the original policy engine and full grid."""
import os,sys,time,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path('repo/code').resolve()))
sys.argv=[sys.argv[0],'base']
import backtest as bt
dest=Path('hourly');dest.mkdir(exist_ok=True)
pol=[('hourly',{}),('leland',{})]+[(fam,prm) for fam,grid in bt.GRID.items() for prm in grid]
assert len(pol)==380
factor=[('threshold',{'theta':p['theta']}) for p in bt.GRID['threshold']]+[('adaptive',dict(theta0=p['theta'],a=.5,b=.25,c=.5)) for p in bt.GRID['threshold']]
Path('hourly/policies.json').write_text(json.dumps({'grid':pol,'factor':factor},indent=1,default=float))
def calc(df,med,model,pol):
 d=df.sort_values(['symbol','time']).reset_index(drop=True)
 new=~d.groupby('symbol').time.diff().eq(pd.Timedelta('1h')).to_numpy();hn=np.r_[~new[1:],False]
 x=dict(newtraj=new,hasnext=hn,sp=np.zeros(len(d)),med={c:med['lag_'+c] for c in ('s_rel','oi','RV6')})
 for name,f in zip(['S','C','Cmark','K','T','call','s_rel','oi','RV6','symbol','iv_RF_MICRO'],['S','mid','mark_price','K','T','call','lag_s_rel','lag_oi','lag_RV6','symbol','iv'+str(model)]):
  x[name]=d[f].to_numpy()
 x['delta_RF_MICRO'],x['gamma_RF_MICRO']=bt.bs_delta_gamma(x['S'],x['K'],x['T'],x['iv_RF_MICRO'],x['call'])
 times,idx=np.unique(d.time.to_numpy()[hn],return_inverse=True)
 sums=lambda arr:np.bincount(idx,arr,minlength=len(times))
 vals=[]
 for family,prm in pol:
  o=bt.run_policy(x,family,prm,2.5)
  vals.append([sums(o['cost']),sums(o['pnl']**2),sums(o['trade'])])
 iv=(d.iv.to_numpy()-x['iv_RF_MICRO'])**2
 return dict(time=times.astype('datetime64[h]').astype(int),n=np.bincount(idx),stats=np.array(vals),iv=sums(iv[hn]))
for a in ['BTC','ETH']:
 for date in ['0701','0715','0729','0812','0826','1007']:
  key=a+date;root=Path('fits')/key
  if (dest/(key+'_test.npz')).exists():raise FileExistsError(key)
  t=time.monotonic()
  while not root.with_suffix('.parquet').exists():
   if time.monotonic()-t>1200:raise RuntimeError('No predictions '+key)
   time.sleep(2)
  p=pd.read_parquet(root.with_suffix('.parquet'));med=json.loads(root.with_suffix('.json').read_text())
  for stage in ['val','test']:
   d=p[p.stage==stage];u=calc(d,med,1,pol)
   if a=='BTC':
    for m in (0,1):
     f=calc(d,med,m,factor)
     u['f'+str(m)]=f['stats'];u['e'+str(m)]=f['iv']
   np.savez_compressed(dest/(key+'_'+stage+'.npz'),**u)
   c,s,h=u['stats'].sum(2).T/u['n'].sum()
   if stage=='val':
    win=np.argmin(np.where(h<=.1,c+.05*np.sqrt(s),np.inf));base=17+np.argmin(np.where(h<=.1,c+.05*np.sqrt(s),np.inf)[17:31])
   print(key,stage,len(u['n']),u['n'].sum(),pol[win],pol[base],np.sqrt(s[win]),h[win]*100,1000*(c[win]-c[base]+.05*(np.sqrt(s[win])-np.sqrt(s[base]))),flush=True)
