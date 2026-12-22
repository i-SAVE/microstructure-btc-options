"""A two-stage comparison. Independent resampling within calendar segments, exact step pooling, and a symmetric attribution of the effect across windows and policy selection vs realized performance."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys,itertools,math
from bounds import blocks
D=Path('results')
pol=json.load(open('hourly/policies.json'))['grid']
hist=pd.read_csv('reference/windows_BTC.csv')
dates=[i[5:].replace('-','') for i in hist.start_utc]
def load(key,stage,ver):
    if ver=='II':
        d=np.load('hourly/'+key+'_'+stage+'.npz')
        return [d[x] for x in ('time','n','stats')]
    d=np.load('variants/'+ver+'/'+key+'_1.npz')
    return [d[stage+'_'+x] for x in ('time','n','grid')]
def score(X,den):
    c,s,f=X.sum(-1).T/den;return np.array([1000*c,np.sqrt(s),f])
def select(X,n,k=.05):
    c,r,f=score(X,n.sum());val=np.where(f<=.1,c+1000*k*r,np.inf)
    j=val.argmin();b=17+val[17:31].argmin()
    assert np.isfinite(val[[j,b]]).all()
    return int(j),int(b),val
def pooled(z):
    c,s,f=np.moveaxis(z,-1,0);r=np.sqrt(s);v=1000*(c[...,0]-c[...,1]);w=50*(r[...,0]-r[...,1])
    return np.stack((v+w,v,w),axis=-1)
def runner(ver='order_rvgap',asset='BTC'):
    prefix=asset+'_'+ver
    rnd=np.random.default_rng(42);counters=[];tot=0;rows=[];sums=[];info=[]
    for step,dt in enumerate(dates):
        key=asset+dt;d=[];sel=[]
        for tag in [ver,'II']:
            vt,vn,V=load(key,'val',tag);tt,tn,T=load(key,'test',tag)
            j,b,val=select(V,vn)
            if tag==ver:
                a=(vt,vn,tt,tn)
            else:
                assert all(np.array_equal(x,y) for x,y in zip(a,(vt,vn,tt,tn)))
            c,r,f=score(T,tn.sum());delta=c[j]-c[b]+50*(r[j]-r[b])
            h=hist.iloc[step]
            print(key,tag,j,b,round(r[j],5),round(100*f[j],5),round(delta,5),flush=True)
            match=np.nan
            if asset=='BTC':
                coll='I' if tag==ver else 'II'
                match=sum([h['rule_'+coll]==pol[j][0],round(r[j],2)==h['rmse_'+coll+'_usdt'],round(f[j]*100,2)==h['trade_pct_'+coll],round(delta,2)==h['diff_'+coll+'_per1000']])
            rows.append([key,tag,tn.sum(),j,b,pol[j][0],json.dumps(pol[j][1]),pol[b][1]['h'],r[j],100*f[j],c[j],r[b],c[b],delta,match,np.sort(val)[1]-val[j],val[13]-val[37],r[13],100*f[13],c[13]-c[b]+50*(r[13]-r[b]),val[365]-val[334]])
            sel.append([j,b]);d.append(T)
        # 2 forecast paths x 2 sets of policy parameters x {map,band} x variable x hour
        arr=np.array(d)[:,np.array(sel)]
        sums.append(arr.sum(-1))
        idx,_=blocks(tt,1999,12,rnd)
        w=np.vstack((np.ones(len(tt)),[np.bincount(a,minlength=len(tt)) for a in idx]))
        tot+=w@tn
        counters.append((w@arr.reshape(-1,len(tt)).T).reshape(2000,2,2,2,3))
    out=pd.DataFrame(rows,columns='key variant steps policy base family parameters h rmse freq_pct cost1000 base_rmse base_cost1000 delta printed_matches_out_of_4 val_gap val_13_minus_37 test_rmse_13 test_pct_13 test_delta_13 val_365_minus_334'.split())
    out.to_csv(D/(prefix+'_windows.csv'),index=False)
    A=np.sum(counters,0)/tot.reshape(-1,1,1,1,1)
    Q=pooled(A);q=Q[0]
    values=[]
    for i,j in itertools.product(range(2),repeat=2):
        v=Q[:,i,j,0]
        values.append([[ver,'II'][i],[ver,'II'][j],*q[i,j],*np.percentile(v[1:],[2.5,97.5])])
    print('pooled',values,flush=True)
    pd.DataFrame(values,columns='data decision diff1000 costs error_weighted lower upper'.split()).to_csv(D/(prefix+'_pooled.csv'),index=False)
    # Symmetric average of two paths: updating the forecasts first and the policy parameters first
    dval=(q[1,0]-q[0,0]+q[1,1]-q[0,1])/2
    dsel=(q[0,1]-q[0,0]+q[1,1]-q[1,0])/2
    arr=np.array(sums);n=len(arr)
    def replace(keyset):
        return pooled(np.sum([x[int(i in keyset),int(i in keyset)] for i,x in enumerate(arr)],0)/tot[0])
    contrib=[]
    scenarios={s:replace(set(s)) for j in range(7) for s in itertools.combinations(range(6),j)}
    for i in range(n):
        change=sum((scenarios[tuple(sorted(s+(i,)))]-scenarios[s])/(n*math.comb(n-1,len(s))) for s in scenarios if i not in s)
        contrib.append(change)
    assert np.allclose(np.sum(contrib,0),q[1,1]-q[0,0]) and np.allclose(dval+dsel,q[1,1]-q[0,0])
    pd.DataFrame(np.array([*contrib,dval,dsel,q[1,1]-q[0,0]]),index=dates+['inputs_fixed_choices','choice_effect','total'],columns=['delta','cost1000','error_weighted']).to_csv(D/(prefix+'_decomposition.csv'))
    if asset=='BTC': print('matched',out.groupby('variant').printed_matches_out_of_4.sum().to_dict(),flush=True)
if __name__=='__main__':runner(*sys.argv[1:])
