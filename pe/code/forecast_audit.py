"""Recompute E0D1 under contiguous contract lags, and count missing feature values."""
import pandas as pd,numpy as np,sys,json
from grid_functions import calc,factor
p=pd.read_parquet('BTC/data/panel.parquet'); spot=pd.read_parquet('BTC/data/spot.parquet')
g=p.groupby('symbol'); ok=g.time.diff()==pd.Timedelta('1h')
for c in ['s_rel','oi','RV6','log_oi']:
 p['lag_'+c]=g[c].shift().where(ok)
p['spot']=spot.RV6.reindex(p.time-pd.Timedelta('1h')).to_numpy()
counts=[]
for dt in ['0701','0715','0729','0812','0826','1007']:
 start=pd.Timestamp('2023'+dt); val=start-pd.Timedelta('14D')
 tr=p[(p.time>=val-pd.Timedelta('42D'))&(p.time<val)].copy()
 ev=p[(p.time>=val)&(p.time<start+pd.Timedelta('14D'))].copy()
 for tag,v in [('train',tr),('val',ev[ev.time<start]),('test',ev[ev.time>=start])]:
    counts.append([dt,tag,len(v),v.lag_RV6.isna().sum(),v.spot.isna().sum(),v.lag_RV6.dropna().size, (v.lag_RV6.dropna()-v.spot).abs().max()])
 med={c:float(tr[c].median()) for c in ('lag_s_rel','lag_oi','lag_RV6','lag_log_oi')}
 ev=ev.fillna(med).merge(pd.read_parquet('variants/order/BTC'+dt+'_0.parquet'),on=['time','symbol'],validate='one_to_one')
 out={}
 for name,d in [('val',ev[ev.time<start]),('test',ev[ev.time>=start])]:
  f=calc(d,med,0,factor);out.update({name+'_'+k:v for k,v in f.items()})
 np.savez_compressed('variants/order_rvgap/BTC'+dt+'_0.npz',**out)
pd.DataFrame(counts,columns='date stage size rv_missing_I rv_missing_II observed_I max_abs_diff'.split()).to_csv('results/lag_counts.csv',index=False)
