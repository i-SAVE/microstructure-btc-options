"""Offline checks of the data snapshot, model selection, figures and coverage. Standard library only."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent
R = P/'results'
ROOT = P/'repo' if (P/'repo').is_dir() else P.parent
if not __debug__:
    sys.exit('Run Python without -O.')

def rows(path):
    with open(path, encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))

def js(path):
    return json.loads(path.read_text(encoding='utf-8'))

def near(a, b):
    assert math.isclose(float(a), float(b), abs_tol=2e-8, rel_tol=1e-10), (a,b)

def snapshot():
    ref = js(P/'reference/github_blobs.json')
    assert len(ref)==28
    for row in ref:
        name = row['path']
        f = ROOT/name
        prior={'README.md':'README_BTC.md','.zenodo.json':'zenodo_BTC.json','CITATION.cff':'CITATION_BTC.cff'}
        if name in prior and ROOT==P.parent:
            f=P/'reference'/prior[name]
        b = f.read_bytes()
        assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==row['expected'], name
    inputs=rows(P/'inputs.csv')
    assert len(inputs)==330 and len({r['name'] for r in inputs})==330
    assert sum(len(r['sha256'])==64 for r in inputs)==306
    print('Original files 28/28. Market manifest 306 available, 24 excluded.')

def market():
    grid = js(P/'hourly/policies.json')['grid']
    assert len(grid)==380 and [i for i,(k,_) in enumerate(grid) if k=='band']==list(range(17,31))
    cal=rows(P/'BTC/calendar.csv')
    assert cal==rows(P/'ETH/calendar.csv')
    tests=[r for r in cal if r['used']=='True']
    assert sum(int(r['test_hours']) for r in tests)==1975
    days=[t['start'][5:].replace('-','') for t in tests]
    plot=rows(P/'figures/data/Fig4.csv')
    clock=[r for r in rows(P/'figures/data/Fig1_windows.csv') if r['used']=='True']
    assert len(days)==len(plot)==len(clock)==6
    hours={d:int(r['test_start_hours']) for d,r in zip(days,clock)}
    assert sum(hours.values())==1964
    records=rows(R/'rolling.csv')
    assert len(records)==18240
    groups=defaultdict(list)
    for r in records:
        g=groups[r['window'],r['path'],r['stage']]
        assert int(r['id'])==len(g)
        c,s,t,n=float(r['cost']),float(r['sse']),int(r['trades']),int(r['steps'])
        assert c>=0 and s>=0 and 0<=t<=n
        if g: assert g[0][3]==n
        if r['stage']=='test': assert int(r['hours'])==hours[r['window'][3:]]
        g.append((c,s,t,n))
    assert len(groups)==48 and all(len(g)==380 for g in groups.values())
    def score(a):
        c,s,_,n=a
        return 1000*c/n+50*math.sqrt(s/n)
    def total(g):
        return score(list(map(sum,zip(*g))))
    labels={'I*':'order_rvgap','II':'II'}
    for asset,N in [('BTC',155659),('ETH',183853)]:
        out=rows(R/f'{asset}_order_rvgap_windows.csv')
        selected={}
        for path,variant in labels.items():
            n=0
            for i,day in enumerate(days):
                key=asset+day
                v=groups[key,path,'val']
                test=groups[key,path,'test']
                def choose(ids):
                    return min((i for i in ids if 10*v[i][2]<=v[i][3]), key=lambda i:score(v[i]))
                j,b=choose(range(380)),choose(range(17,31))
                selected[day,path]=(j,b)
                a,base=test[j],test[b]
                n+=a[3]
                ref,=[w for w in out if w['key']==key and w['variant']==variant]
                assert (j,b,a[3])==(int(ref['policy']),int(ref['base']),int(ref['steps']))
                assert grid[j][0]==ref['family'] and grid[j][1]==json.loads(ref['parameters'])
                near(score(a)-score(base),ref['delta'])
                near(math.sqrt(a[1]/a[3]),ref['rmse'])
                near(100*a[2]/a[3],ref['freq_pct'])
                if asset=='BTC':
                    near(ref['delta'],plot[i]['I_star' if path=='I*' else 'II'])
            assert n==N
        def pooled(data,choice):
            z=[[],[]]
            for day in days:
                ids=selected[day,choice(day)]
                for col,index in enumerate(ids):
                    z[col].append(groups[asset+day,data,'test'][index])
            return total(z[0])-total(z[1])
        q={}
        for a in labels:
            for b in labels:
                x=q[a,b]=pooled(a,lambda d:b)
                rr,=[r for r in rows(R/f'{asset}_order_rvgap_pooled.csv') if r['data']==labels[a] and r['decision']==labels[b]]
                near(x,rr['diff1000'])
                near(x,float(rr['costs'])+float(rr['error_weighted']))
        print(f"{asset}  {N} steps  I* {q['I*','I*']:+.7f}  II {q['II','II']:+.7f}")
        if asset=='BTC':
            h=rows(P/'reference/windows_BTC.csv')
            for path,col,target in [('I*','I',19),('II','II',24)]:
                count=0
                for day,r in zip(days,h):
                    x,=[w for w in out if w['key']==asset+day and w['variant']==labels[path]]
                    count+=int(x['family']==r['rule_'+col])
                    for k,u in [('rmse','rmse_'+col+'_usdt'),('freq_pct','trade_pct_'+col),('delta','diff_'+col+'_per1000')]:
                        count+=int(round(float(x[k]),2)==float(r[u]))
                assert count==target
            near(pooled('II',lambda d:'I*' if d=='0812' else 'II'),-2.839494643789294)
            assert sum(float(r['I_star'])*float(r['II'])<0 for r in plot)==3
    d=js(R/'factor.json')['12']
    for i,x in [(1,5.689),(2,2.699)]:
        v=(d['cost'][i][0]-d['cost'][0][0])+50*(d['RMSE'][i][0]-d['RMSE'][0][0])
        assert round(v,3)==x
    q=rows(R/'revised_quantiles.csv')
    assert len(q)==12 and sum(float(r['old_q1'])>1e5 for r in q)==11
    for r in q:
        m=plot[days.index(r['key'][3:])]
        near(m[r['key'][:3]+'_M1R'],r['q1_reg'])
        near(m[r['key'][:3]+'_M1'],r['old_q1'])
    assert [sum(int(r[k]) for r in q) for k in ('zero_F','unsupported_F','unsupported_pairs')]==[76,103,182]
    for method,expected in [('M0C_HD',1),('M1C_HD',2)]:
        x=[r for r in rows(R/'hd_decisions.csv') if r['method']==method]
        assert len(x)==36 and all(int(r['n_admit'])==0 for r in x)
        assert sum(r['base_certified']=='True' for r in x)==3*expected
    print('24 validation selections, 8 pooled comparisons, 3 sign changes, 12 critical-value pairs OK.')

def figures():
    directory=P/'figures/data'
    d=js(ROOT/'data/backtest_results.json')
    v=js(directory/'fig3_data.json')
    keys=['threshold','band','ww','adaptive']
    def coords(r): return [r['test']['cost'],r['test']['rmse']]
    for key,tag,label in zip(keys,['circ','sq','tri','dia'],['Порог','Полоса','Уолли–Уилмотт','Адаптивный порог']):
        assert [coords(r) for r in d['frontier'][key]]==v['points'][tag]
        assert [r['share']*100 for r in d['regimes']['rv_t'][key]]==v['bars'][label]
    policy=d['policies']['2.5']
    assert [coords(policy[k]) for k in keys]==v['points']['ring']
    assert [coords(policy[k]) for k in ['hourly','leland']]==v['points']['x']
    f=js(directory/'fig2_data.json')
    for tag,a,b in [('calc','estimation_results','extra_results'),('mid','estimation_mid_results','hedge_quote_iv')]:
        u=js(ROOT/f'data/{a}.json')['estimation']
        w=js(ROOT/f'data/{b}.json')
        if tag=='calc': w=w['hourly_models']
        for k,name in zip(['BS','PARAM','GB_GEO','RF_GEO','RF_MICRO'],f['rows']):
            q=f['a'][name][tag]
            near(q['est'],u[k]['rmse_test'])
            assert [q['lo'],q['hi']]==u[k]['ci_test']
            q=f['b'][name][tag]
            near(q['est'],w['BS']['rmse']-w[k]['rmse'])
            assert [q['lo'],q['hi']]==w[k]['ci' if tag=='calc' else 'gain_vs_BS_ci']
    print('Figure inputs match the source results.')

def simulations():
    data={}
    seen=set()
    for name,n in zip('calibration_train continuous discrete stress large positive hd_cal hd_check'.split(),[2640,1920,720,240,120,720,240,240]):
        arr=data[name]=rows(R/(name+'.csv'))
        seeds={int(r['seed']) for r in arr}
        assert len(arr)==len(seeds)==n and seen.isdisjoint(seeds)
        seen.update(seeds)
    assert len(seen)==6840
    for name,tag in [('calibration_train','frozen'),('hd_cal','hd_frozen')]:
        assert hashlib.sha256((R/(name+'.csv')).read_bytes()).hexdigest()==js(R/(tag+'.json'))['sha256']
    for method,y,x,expected,positive in [('M0C','t0','q0',(109,205,227),344),('M1C','t1','qr',(112,216,230),348)]:
        def critical(z):
            return max(sorted(float(r[y])/float(r[x]) for r in z[i:i+240])[228] for i in range(0,len(z),240))
        c=critical(data['calibration_train'])
        h=max(c,critical(data['hd_cal']))
        near(c,js(R/'frozen.json')[method])
        near(h,js(R/'hd_frozen.json')[method])
        counts=[]
        for name,value,field in [('large',c,method),('hd_check',c,method),('hd_check',h,method+'_HD')]:
            flags=[int(float(r[y])<=value*float(r[x])) for r in data[name]]
            assert flags==[int(r[field]) for r in data[name]]
            counts.append(sum(flags))
        assert tuple(counts)==expected
        assert sum(int(r[method+'_0.05_good']) for r in data['positive'])==positive
        for weight in ['0.01','0.05']:
            for result in ['good','bad']:
                assert sum(int(r[f'{method}_{weight}_{result}']) for r in data['discrete'])==0
        print(f'{method}  380 rules  {counts[0]}/120 transfer  {counts[1]}/240 -> {counts[2]}/240 held out')
    for a in rows(P/'tables/table09.csv'):
        sub=[r for r in data['continuous'] if float(r['rho'])==float(a['r']) and float(r['omega'])==float(a['ω'])]
        assert len(sub)==240
        for k in ['M0','M1','M1R','M0C','M1C']:
            val=sum(int(x[k]) for x in sub)*100/240
            assert abs(val-float(a[k.replace('M','М').replace('C','С')]))<=.05000001
    print('6840 distinct seeds, both calibrations, table 9 and rare-trade checks OK.')

if __name__=='__main__':
    snapshot()
    market()
    figures()
    simulations()
