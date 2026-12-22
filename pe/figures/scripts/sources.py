"""Generate plot coordinates from original statistics, with no digitization."""
from pathlib import Path
from datetime import date, timedelta
import csv, json
F = Path(__file__).resolve().parents[1]
P = F.parent
O = F / 'data'
O.mkdir(exist_ok=True)
if (F / 'inputs').is_dir():
    P = F / 'inputs'
B = P / 'repo' / 'data' if (P / 'repo').is_dir() else P.parent / 'data'

def read_csv(f):
    with open(f, encoding='utf-8-sig', newline='') as fp:
        return list(csv.DictReader(fp))

def write_csv(name, fields, rows):
    with open(O / (name+'.csv'), 'w', encoding='utf-8-sig', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(fields.split())
        out.writerows(rows)

def write_json(name, data):
    (O / (name+'.json')).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def load(name):
    return json.loads((B / (name+'.json')).read_text(encoding='utf-8'))

cal = read_csv(P/'BTC/calendar.csv')
assert cal == read_csv(P/'ETH/calendar.csv')
hours = {a['start_utc']:int(a['hours']) for a in read_csv(P/'reference/windows_BTC.csv')}
rows = []
for r in cal:
    a = date.fromisoformat(r['start'])
    v, e = a-timedelta(days=14), a+timedelta(days=14)
    tr = max(date(2023,5,18), v-timedelta(days=42))
    counts = [int(r[k+'_hours']) for k in ('train','val','test')]
    assert (min(counts)>=168) == (r['used']=='True') == (a.isoformat() in hours)
    rows.append([tr,v,a,e,*counts,hours.get(a.isoformat(),''),r['used']])
assert len(hours)==6 and sum(hours.values())==1964
write_csv('Fig1_windows','train_start val_start test_start test_end_exclusive train_observed val_observed test_observed test_start_hours used',rows)

D = {'rows':['Постоянная IV','Поверхность','Бустинг','Лес, базовый','Лес, полный'],'a':{},'b':{}}
rows = []
for panel in 'ab':
    for name,key in zip(D['rows'], ('BS','PARAM','GB_GEO','RF_GEO','RF_MICRO')):
        item = D[panel][name] = {}
        for price in ['calc','mid']:
            mid = price=='mid'
            if panel=='a':
                q = load('estimation_mid_results' if mid else 'estimation_results')['estimation'][key]
                x = q['rmse_test']
                lo,hi = q['ci_test']
            else:
                q = load('hedge_quote_iv') if mid else load('extra_results')['hourly_models']
                x = q['BS']['rmse']-q[key]['rmse']
                lo,hi = q[key]['gain_vs_BS_ci' if mid else 'ci']
            assert lo<=x<=hi
            item[price] = dict(est=x,lo=lo,hi=hi)
            rows.append([panel,name,price,x,lo,hi])
write_json('fig2_data',D)
write_csv('Fig2','panel model price estimate ci_low ci_high',rows)
d = load('backtest_results')
p = d['policies']['2.5']
rules = ['threshold','band','ww','adaptive']
labels = ['Порог','Полоса','Уолли–Уилмотт','Адаптивный порог']
point = lambda r:[r['test']['cost'],r['test']['rmse']]
points = {k:list(map(point,d['frontier'][r])) for k,r in zip(('circ','sq','tri','dia'),rules)}
assert list(map(len,points.values())) == [15,14,25,24]
points['ring'] = [point(p[r]) for r in rules]
points['x'] = [point(p[r]) for r in ['hourly','leland']]
bars = {l:[100*a['share'] for a in d['regimes']['rv_t'][r]] for l,r in zip(labels,rules)}
write_json('fig3_data',dict(points=points,bars=bars))
write_csv('Fig3a','series index cost_usdt rmse_usdt',[[k,i,*xy] for k,sub in points.items() for i,xy in enumerate(sub)])
write_csv('Fig3b','rule low_rv mid_rv high_rv',[[l,*a] for l,a in bars.items()])
d = read_csv(P/'results/BTC_order_rvgap_windows.csv')
v = {(r['key'],r['variant']):float(r['delta']) for r in d}
q = {r['key']:[float(r[x]) for x in ('q1_reg','old_q1')] for r in read_csv(P/'results/revised_quantiles.csv')}
dates = [date.fromisoformat(x) for x in hours]
rows = []
for dt in dates:
    suffix = dt.strftime('%m%d')
    rows.append([dt.strftime('%d.%m'),v['BTC'+suffix,'order_rvgap'],v['BTC'+suffix,'II'],*q['BTC'+suffix],*q['ETH'+suffix]])
assert len(q)==len(v)==12 and sum(a*b<0 for _,a,b,*_ in rows)==3
write_csv('Fig4','date I_star II BTC_M1R BTC_M1 ETH_M1R ETH_M1',rows)
write_json('Fig4.provenance',dict(dates_utc_2023=[x[0] for x in rows],I_star=[x[1] for x in rows],II=[x[2] for x in rows],critical=[dict(key=k,q1_reg=x,old_q1=y) for k,(x,y) in q.items()],kappa=.05,scale=1000,bootstrap=1999,external_calibration=False))
