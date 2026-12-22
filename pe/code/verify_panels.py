"""Assert input rows, keys, forecasts, aggregation frequencies and historical printed readouts."""
import pandas as pd,numpy as np,glob,hashlib,json
from pathlib import Path
rows=[]
for a,count,symbols,steps in [('BTC',313612,750,155659),('ETH',356500,818,183853)]:
    p=pd.read_parquet(a+'/data/panel.parquet')
    assert len(p)==count and p.symbol.nunique()==symbols and not p.duplicated(['time','symbol']).any()
    assert p.equals(p.sort_values(['time','symbol']))
    p['lag_s_rel']=p.groupby('symbol').s_rel.shift().where(p.groupby('symbol').time.diff()==pd.Timedelta('1h'))
    p['lag_log_oi']=p.groupby('symbol').log_oi.shift().where(p.groupby('symbol').time.diff()==pd.Timedelta('1h'))
    p['lag_oi']=p.groupby('symbol').oi.shift().where(p.groupby('symbol').time.diff()==pd.Timedelta('1h'))
    p['lag_RV6']=pd.read_parquet(a+'/data/spot.parquet').RV6.reindex(p.time-pd.Timedelta('1h')).to_numpy()
    cols=['lag_s_rel','lag_log_oi','lag_oi','lag_RV6']
    cal=pd.read_csv(a+'/calendar.csv')
    totals=[0,0]
    for r in cal.itertuples():
        t=pd.Timestamp(r.start);key=a+t.strftime('%m%d');v=t-pd.Timedelta('14D')
        tr=p[(p.time>=v-pd.Timedelta('42D'))&(p.time<v)]
        ev=p[(p.time>=v)&(p.time<t+pd.Timedelta('14D'))].copy()
        ev['stage']=np.where(ev.time<t,'val','test')
        hours=[tr.time.nunique(),ev[ev.stage=='val'].time.nunique(),ev[ev.stage=='test'].time.nunique()]
        assert hours==[r.train_hours,r.val_hours,r.test_hours] and (min(hours)>=168)==r.used
        if not r.used:continue
        med=tr[cols].median().to_dict()
        assert med==json.load(open('fits/'+key+'.json'))
        pred=pd.read_parquet('fits/'+key+'.parquet')
        assert ev.fillna(med).reset_index(drop=True).equals(pred[ev.columns].reset_index(drop=True)),key
        assert pred.iv1.notna().all() and (pred.iv1>0).all()
        assert tr.time.max()<pred.time.min() and pred[pred.stage=='val'].time.max()<pred[pred.stage=='test'].time.min()
        for stage in ['val','test']:
            d=pred[pred.stage==stage].sort_values(['symbol','time']).reset_index(drop=True)
            take=d.groupby('symbol').time.diff().eq(pd.Timedelta('1h')).shift(-1,fill_value=False)
            times,n=np.unique(d.time[take].to_numpy().astype('datetime64[h]').astype(int),return_counts=True)
            X=np.load('hourly/'+key+'_'+stage+'.npz')
            assert np.array_equal(n,X['n']) and np.array_equal(times,X['time'])
            arr=X['stats'];assert arr.shape==(380,3,len(n)) and np.isfinite(arr).all() and np.min(arr)>=0 and (arr[:,2]<=n).all()
            digest=hashlib.sha256(''.join(f'{s} {h}\n' for s,h in zip(d.symbol[take],d.time[take])).encode()).hexdigest()
            rows.append([key,stage,len(tr),len(d),len(n),n.sum(),digest,tr.time.max(),d.time.min(),d.time.max()])
            if stage=='test':totals[0]+=len(n);totals[1]+=n.sum()
    print(a,len(p),symbols,'contracts',totals,'test hours and steps')
    assert totals==[1964,steps]
assert len(rows)==24
pd.DataFrame(rows,columns='key stage ntrain nrows hours steps sha256_step_keys train_last first last'.split()).to_csv('results/panel_check.csv',index=False)
