"""Independent walk-forward experiment. Use [start,end), lag by a full observed hour, no test refit."""
from pathlib import Path
import numpy as np,pandas as pd,sys,time,json
from sklearn.ensemble import RandomForestRegressor
dest=Path('fits');dest.mkdir(exist_ok=True)
geo=['k','T','call'];extra=['lag_s_rel','lag_log_oi','lag_RV6']
for a in ['BTC','ETH']:
 p=pd.read_parquet(a+'/data/panel.parquet')
 spot=pd.read_parquet(a+'/data/spot.parquet')
 for c in ['s_rel','log_oi','oi']:
  p['lag_'+c]=p.groupby('symbol')[c].shift().where(p.groupby('symbol').time.diff()==pd.Timedelta('1h'))
 p['lag_RV6']=spot.RV6.reindex(p.time-pd.Timedelta('1h')).to_numpy()
 calendar=[]
 for start in pd.date_range('2023-07-01','2023-10-21',freq='14D'):
  f=dest/(a+start.strftime('%m%d'));val=start-pd.Timedelta('14d')
  tr=p[(p.time>=val-pd.Timedelta('42d'))&(p.time<val)].copy()
  ev=p[(p.time>=val)&(p.time<start+pd.Timedelta('14d'))].copy()
  ev['stage']=np.where(ev.time<start,'val','test')
  hours=[tr.time.nunique(),ev[ev.stage=='val'].time.nunique(),ev[ev.stage=='test'].time.nunique()]
  calendar.append([str(start.date()),*hours,min(hours)>=168])
  if min(hours)<168:continue
  if Path(str(f)+'.parquet').exists():raise FileExistsError(f)
  med={c:float(tr[c].median()) for c in extra+['lag_oi']}
  tr=tr.fillna(med);ev=ev.fillna(med)
  for m in ([1,0] if a=='BTC' else [1]):
   cols=geo+(extra if m else [])
   t=time.time()
   rf=RandomForestRegressor(n_estimators=120,max_depth=12,min_samples_leaf=20,n_jobs=2,random_state=42)
   rf.fit(tr[cols],tr.iv)
   ev['iv'+str(m)]=rf.predict(ev[cols])
   print(f,m,len(tr),len(ev),round(time.time()-t,2),flush=True)
  Path(str(f)+'.json').write_text(json.dumps(med))
  ev.to_parquet(str(f)+'.tmp',index=False)
  Path(str(f)+'.tmp').rename(str(f)+'.parquet')
 pd.DataFrame(calendar,columns=['start','train_hours','val_hours','test_hours','used']).to_csv(a+'/calendar.csv',index=False)
