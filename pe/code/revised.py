"""Read each market window, reselect without test information, then pool on test."""
import numpy as np,pandas as pd,math,json,sys
from pathlib import Path
from market import keys
from engine import upper
from bounds import blocks
D=Path('results')
def run():
    cf=json.loads((D/'frozen.json').read_text())
    rows=[];qvals=[];totals=[];primary=pd.read_csv('reference/decisions.csv',dtype={'window':str})
    for a in ('BTC','ETH'):
        pools=[]
        for key in [k for k in keys if k.startswith(a)]:
            d=dict(np.load('regular/'+key+'.npz'));old=dict(np.load('bounds/'+key+'.npz'))
            q0,qr,q1=d['q']
            C,R,F=d['C'],d['R'],d['F']
            b=int(np.argmin(np.where(F<=.1,C+.05*R,np.inf)[17:31])+17);assert b==old['base']
            l=b-17
            crit={'M0_s':(0,q0),'M1R':(1,qr),'M0C':(0,q0*cf['M0C']),'M1C':(1,qr*cf['M1C'])}
            qvals.append([key,b,old['q0'],q1,q0,qr,crit['M0C'][1],crit['M1C'][1],sum(F==0),sum(~d['okf']),5306-d['ok'].sum(),*d['zeros']])
            # Pick the minimizing feasible rule, always requiring strict improvement.
            sel=[]
            for name,(m,q) in crit.items():
                for k in (.01,.05,.2):
                    u,h=upper(d,m,q,k,l);ok=(u<0)&(h<=.10)
                    j=int(np.argmin(np.where(ok,u,np.inf))) if ok.any() else b
                    assert j==b or (d['ok'][j,l] and d['okf'][j] and u[j]<0 and h[j]<=.1)
                    sel.append((name,k,q,j,h[j],h[b],u[j] if j!=b else np.nan,ok.sum()))
            z=dict(np.load('hourly/'+key+'_test.npz'))
            n=z['n'].sum();c,s,f=z['stats'].sum(2).T/n;r=np.sqrt(s)
            for name,k,q,j,hj,hb,uj,nok in sel:
                diff=1000*(c[j]-c[b]+k*(r[j]-r[b]))
                rows.append([key,a,name,k,q,b,j,nok,j!=b,diff,diff>0,f[j],f[j]>.10,hj,hb,hb<=.1,uj])
            pools.append((z,z['stats'][[b]+[i[3] for i in sel]]))
        assert len(pools)==6
        rng=np.random.default_rng(42);agg=0;cnt=0
        for z,records in pools:
            t=z['time'];ii,_=blocks(t,1999,12,rng)
            w=np.vstack((np.ones(len(t)),[np.bincount(y,minlength=len(t)) for y in ii]))
            agg+=w@records.reshape(-1,len(t)).T;cnt+=w@z['n']
        c,s,f=(agg.reshape(2000,-1,3)/cnt[:,None,None]).transpose(2,0,1)
        for col,(name,k,*_) in enumerate(sel,1):
            v=1000*(c[:,col]-c[:,0]+k*(np.sqrt(s[:,col])-np.sqrt(s[:,0])))
            totals.append([a,name,k,v[0],*np.percentile(v[1:],[2.5,97.5])])
    x=pd.DataFrame(rows,columns='key asset method k q base rule n_admit switch delta worse freq breach upper_F upper_base base_certified upper_delta'.split())
    q=pd.DataFrame(qvals,columns='key base old_q0 old_q1 q0_screen q1_reg q0_final q1_final zero_F unsupported_F unsupported_pairs zero_rep_F zero_rep_D'.split())
    assert len(x)==144 and len(q)==12 and q.zero_F.sum()==76
    y=x.groupby(['asset','method','k'])[['switch','worse','breach','base_certified']].sum().reset_index().merge(pd.DataFrame(totals,columns='asset method k diff1000 lo hi'.split()),validate='one_to_one')
    x.to_csv(D/'revised_decisions.csv',index=False);y.to_csv(D/'revised_pooled.csv',index=False);q.to_csv(D/'revised_quantiles.csv',index=False)
    print(q.to_string(index=False));print(y.to_string(index=False))
if __name__=='__main__':run()
