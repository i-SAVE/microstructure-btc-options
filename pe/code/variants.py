"""One-factor-at-a-time reconstruction of the rolling procedure."""
from pathlib import Path
import pandas as pd,numpy as np,sys,json,time,os
from sklearn.ensemble import RandomForestRegressor
args=sys.argv[1:]
# reuse verbatim policy code without executing the file-level loop
from grid_functions import calc,pol,factor
a,variant,models,*dates=args
dates=dates or ['0701','0715','0729','0812','0826','1007']
p=pd.read_parquet(a+'/data/panel.parquet'); spot=pd.read_parquet(a+'/data/spot.parquet')
geo=['k','T','call'];extra=['lag_s_rel','lag_log_oi','lag_RV6']
g=p.groupby('symbol')
ok=g.time.diff()==pd.Timedelta('1h')
for c in ['s_rel','log_oi','oi']:
 p['lag_'+c]=g[c].shift() if 'skipgap' in variant else g[c].shift().where(ok)
p['lag_RV6']=spot.RV6.reindex(p.time-pd.Timedelta('1h')).to_numpy()
if 'rvgap' in variant:p.loc[~ok,'lag_RV6']=np.nan
if 'raw' in variant:extra[1]='lag_oi'
if 'order' in variant: p=p.sort_values(['symbol','time'])
if 'sorttime' in variant:p=p.sort_values(['symbol','time']).sort_values('time',kind='quicksort')
if 'features' in variant:extra=['lag_RV6','lag_s_rel',extra[1]]
D=Path('variants')/variant;D.mkdir(parents=True,exist_ok=True)
for dt in dates:
 start=pd.Timestamp('2023'+dt); val=start-pd.Timedelta('14D')
 tr=p[(p.time>=val-pd.Timedelta('42D'))&(p.time<val)].copy()
 ev=p[(p.time>=val)&(p.time<start+pd.Timedelta('14D'))].copy()
 ev['stage']=np.where(ev.time<start,'val','test')
 med={c:float(tr[c].median()) for c in set(extra+['lag_oi'])}
 tr=tr.fillna(med);ev=ev.fillna(med)
 for m in models:
  key=a+dt+'_'+m;dest=D/(key+'.npz')
  if dest.exists():raise FileExistsError(dest)
  t=time.time();cols=geo+(extra if m=='1' else [])
  rf=RandomForestRegressor(n_estimators=120,max_depth=12,min_samples_leaf=20,n_jobs=int(os.environ.get('RF_THREADS','2')),random_state=42)
  rf.fit(tr[cols],tr.iv);ev['iv'+m]=rf.predict(ev[cols])
  ev[['symbol','time','iv'+m]].sort_values(['time','symbol']).to_parquet(D/(key+'.parquet'),index=False)
  out={}
  for stage in ['val','test']:
   dd=ev[ev.stage==stage];f=calc(dd,med,int(m),factor)
   out.update({stage+'_'+k:v for k,v in f.items()})
   if m=='1':
    z=calc(dd,med,int(m),pol)
    out[stage+'_grid']=z['stats']
    c,s,h=z['stats'].sum(2).T/z['n'].sum();risk=np.sqrt(s);crit=1000*(c+.05*risk)
    if stage=='val':
     score=np.where(h<=.1,crit,np.inf);win=score.argmin();base=17+score[17:31].argmin()
    else:print(variant,key,'choice',win,base, risk[win],h[win]*100,crit[win]-crit[base],'#13',risk[13],h[13]*100,crit[13]-crit[base], 'regret',crit[win]-np.where(np.isfinite(score),crit,np.inf).min(),flush=True)
  np.savez_compressed(dest,**out)
  print(variant,key,len(tr),round(time.time()-t,1),flush=True)
for m in models:
 vals=[]
 for dt in ['0701','0715','0729','0812','0826','1007']:
  item=D/(a+dt+'_'+m+'.npz')
  if not item.exists():break
  q=np.load(item);c,s,h=q['val_stats'].sum(2).T/q['val_n'].sum()
  idx=np.argmin(np.where(h<=.1,c+.05*np.sqrt(s),np.inf).reshape(2,15),1)+np.array([0,15])
  vals.append(np.r_[q['test_n'].sum(),q['test_stats'][idx].sum(-1).ravel(),q['test_iv'].sum()])
 if len(vals)==6:
  v=np.sum(vals,0);print('FOOTPRINT',a,variant,m,v[0],*(v[1:]/v[0]*np.array([1000,1,1,1000,1,1,1]))**np.array([1,.5,1,1,.5,1,.5]),flush=True)
