"""Diagnostic change of one input at a time on two originally discordant dates."""
from compare import load,score,select,pol,dates
import pandas as pd,numpy as np
rows=[]
for dt in ('0812','1007'):
    key='BTC'+dt
    for v in ['II','order','order_rvgap']:
        vt,vn,V=load(key,'val',v);tt,tn,T=load(key,'test',v)
        j,b,o=select(V,vn)
        c,r,f=score(T,tn.sum());w=c+50*r
        i1,i2=(13,37) if dt=='0812' else (365,334)
        rows.append([key,v,j,b,pol[j][0],w[j]-w[b],i1,i2,o[i1]-o[i2],w[i1]-w[b],w[i2]-w[b],r[j],100*f[j],o[i1]-o.min(),o[i2]-o.min()])
x=pd.DataFrame(rows,columns='key variant j b family diff1000 p1 p2 val_1_minus_2 test_1 test_2 rmse freq_pct val_1_minus_min val_2_minus_min'.split())
x.to_csv('results/bridge.csv',index=False)
print(x.to_string(index=False))
