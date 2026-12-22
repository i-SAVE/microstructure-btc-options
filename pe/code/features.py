"""Diagnostic: can E0D1, which uses no feature lags for training, distinguish plausible lag conventions?"""
import pandas as pd,numpy as np
from grid_functions import calc, factor
p=pd.read_parquet('BTC/data/panel.parquet'); spot=pd.read_parquet('BTC/data/spot.parquet')
g=p.groupby('symbol'); ok=g.time.diff()==pd.Timedelta('1h')
for c in ['s_rel','oi','RV6']:
 p['shift_'+c]=g[c].shift()
 p['lag_'+c]=p['shift_'+c].where(ok)
p['spot']=spot.RV6.reindex(p.time-pd.Timedelta('1h')).to_numpy()
res={}
for dt in ['0701','0715','0729','0812','0826','1007']:
 start=pd.Timestamp('2023'+dt); val=start-pd.Timedelta('14D')
 tr=p[(p.time>=val-pd.Timedelta('42D'))&(p.time<val)].copy()
 ev=p[(p.time>=val)&(p.time<start+pd.Timedelta('14D'))].copy()
 ev=ev.merge(pd.read_parquet('variants/order/BTC'+dt+'_0.parquet'),on=['time','symbol'],validate='one_to_one')
 for lg,rv,medtype in [('lag','spot','lagged'),('lag','lag_RV6','lagged'),('shift','shift_RV6','lagged'),('shift','spot','lagged'),('lag','spot','current')]:
  u=ev.copy();med={}
  for c in ['s_rel','oi','RV6']:
   col=rv if c=='RV6' else lg+'_'+c
   m=float(tr[col if medtype=='lagged' else c].median())
   med['lag_'+c]=m;u['lag_'+c]=ev[col].fillna(m)
  valdata=calc(u[u.time<start],med,0,factor[15:]);c,s,f=valdata['stats'].sum(2).T/valdata['n'].sum()
  win=np.where(f<=.1,c+.05*np.sqrt(s),np.inf).argmin()
  z=calc(u[u.time>=start],med,0,[factor[15+win]])
  res.setdefault((lg,rv,medtype),[]).append(np.r_[z['n'].sum(),z['stats'].sum(2)[0],win])
for key,rows in res.items():
 v=np.sum(rows,0);print(key,1000*v[1]/v[0],np.sqrt(v[2]/v[0]),np.array(rows)[:,4])
