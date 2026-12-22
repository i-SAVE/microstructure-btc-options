"""Control: re-estimate the 4 rows in v4/data/factor_BTC.csv for the reconstructed configuration."""
import numpy as np,pandas as pd
from pathlib import Path
dd=Path('variants/order_rvgap')
total=0;ss=0;e=0
for dt in ['0701','0715','0729','0812','0826','1007']:
    zs=[dict(np.load(dd/('BTC'+dt+'_'+m+'.npz'))) for m in ['0','1']]
    total+=zs[0]['test_n'].sum()
    assert np.array_equal(zs[0]['test_n'],zs[1]['test_n'])
    selected=[]
    for d in (0,1):
        for z in zs:
            C,S,F=z['val_stats'][15*d:15*d+15].sum(2).T/z['val_n'].sum()
            j=15*d+np.argmin(np.where(F<=.10,C+.05*np.sqrt(S),np.inf))
            selected.append(z['test_stats'][j].sum(1))
    ss+=np.array(selected)
    e+=np.array([z['test_iv'].sum() for z in zs])
c,s,f=ss.T/total;print('E1-E0',np.diff(np.sqrt(e/total)),flush=True)
rows=pd.read_csv('reference/factor_BTC.csv').iloc[:4].copy()
rows['rmse_replay']=np.sqrt(s);rows['cost_replay']=1000*c
rows.to_csv('results/reconstructed_factor.csv',index=False)
print(rows.to_string(index=False))
