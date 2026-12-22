"""Fixed-choice trading and financing stresses for version II. No claim of executable quotes."""
import sys
import pandas as pd,numpy as np,json
from pathlib import Path
from grid_functions import bt,pol
dates='0701 0715 0729 0812 0826 1007'.split();tot=[];prm=[]
for asset in ['BTC','ETH']:
 for dt in dates:
    key=asset+dt;z=np.load('hourly/'+key+'_val.npz');w=np.load('hourly/'+key+'_test.npz')
    med=json.loads(Path('fits/'+key+'.json').read_text())
    c,s,f=z['stats'].sum(2).T/z['n'].sum();sc=np.where(f<=.1,c+.05*np.sqrt(s),np.inf)
    ids=[sc.argmin(),0,1]+[i+sc[i:j].argmin() for i,j in [(2,17),(17,31),(31,56),(56,380)]]
    p=pd.read_parquet('fits/'+key+'.parquet')
    d=p[p.stage=='test'].sort_values(['symbol','time']).reset_index(drop=True)
    new=~d.groupby('symbol').time.diff().eq(pd.Timedelta('1h')).to_numpy();hn=np.r_[~new[1:],False]
    x=dict(newtraj=new,hasnext=hn,sp=np.zeros(len(d)),med={c:med['lag_'+c] for c in ('s_rel','oi','RV6')})
    for name,col in zip(['S','C','Cmark','K','T','call','s_rel','oi','RV6','symbol','iv_RF_MICRO'],['S','mid','mark_price','K','T','call','lag_s_rel','lag_oi','lag_RV6','symbol','iv1']):
        x[name]=d[col].to_numpy()
    x['delta_RF_MICRO'],x['gamma_RF_MICRO']=bt.bs_delta_gamma(x['S'],x['K'],x['T'],x['iv_RF_MICRO'],x['call'])
    for j,fam in zip(ids,['map','hourly','leland','threshold','band','ww','adaptive']):
        o=bt.run_policy(x,*pol[j],2.5)
        actual=np.array([o['cost'].sum(),np.square(o['pnl']).sum(),o['trade'].sum()])
        assert np.allclose(actual,w['stats'][j].sum(1),rtol=1.e-10,atol=1.e-8)
        prm.append([key,fam,j,sc[j],f[j],bool(f[j]<=.1)])
        notional=o['turn']*x['S'][hn]
        funding=np.abs(o['phi'][hn])*x['S'][hn]*.05/8760
        high=x['s_rel'][hn]>med['lag_s_rel']
        friction=notional*.0001
        illiquid=notional*.0005*high
        opening=new[hn]*np.abs(o['phi'][hn])*x['S'][hn]*.00025
        for tag,extra in [('fixed',0.),('slip_1bp',friction),('spread_stress',illiquid),('carry_5pct',funding),('open',opening),('combined',funding+friction+illiquid+opening)]:
            tot.append([asset,dt,tag,fam,j,len(notional),o['trade'].sum(),np.sum(o['cost']+extra),np.square(o['pnl']-extra).sum()])
records=pd.DataFrame(tot,columns='asset date scenario family id n trades cost sse'.split())
records.to_csv('results/stress_windows.csv',index=False)
pd.DataFrame(prm,columns='key family id objective_val freq_val eligible'.split()).to_csv('results/stress_choices.csv',index=False)
out=records.groupby(['asset','scenario','family'])[['n','trades','cost','sse']].sum().reset_index()
out['cost1000']=1000*out.cost/out.n;out['rmse']=np.sqrt(out.sse/out.n);out['freq_pct']=100*out.trades/out.n
out['criterion']=out.cost1000+50*out.rmse
out=out.merge(out[out.family=='band'][['asset','scenario','criterion']].rename(columns={'criterion':'base'}),on=['asset','scenario'])
out['diff1000']=out.criterion-out.base
out.to_csv('results/stress_costs.csv',index=False)
print(out[out.family=='map'][['asset','scenario','diff1000']].to_string(index=False))
