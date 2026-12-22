"""Small public availability probe, never used in the confirmatory estimates."""
import csv,urllib.request as u,datetime as dt,concurrent.futures as cf
def probe(pair):
    a,d=pair
    url=f'https://data.binance.vision/data/option/daily/EOHSummary/{a}USDT/{a}USDT-EOHSummary-{d}.zip'
    try:
        req=u.Request(url)
        with u.urlopen(req,timeout=22) as r:
            return [a,d,url,r.status,r.read(4).hex(),r.getheader('Content-Length')]
    except Exception as e:return [a,d,url,str(e),'','']
with cf.ThreadPoolExecutor(4) as ex,open('results/availability.csv','w') as f:
    w=csv.writer(f);w.writerow(['asset','date','url','http','magic4','bytes'])
    for row in ex.map(probe,[(a,d) for a in ('BTC','ETH') for d in ['2023-10-07']+[f'{y}-{m:02d}-15' for y in (2024,2025) for m in (1,4,7,10)]]):
        w.writerow(row);print(row[:2],row[3:],flush=True)
