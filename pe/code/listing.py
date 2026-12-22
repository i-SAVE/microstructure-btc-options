"""Public Binance index for comparable hourly summaries."""
import urllib.request as U, urllib.parse as P
from pathlib import Path
from xml.etree import ElementTree as E
import csv
D=Path('reference/index');D.mkdir(exist_ok=True)
with open('results/public_index.csv','w') as f:
 w=csv.writer(f);w.writerow(['symbol','url','complete','n_files','first','last','files2024','files2025'])
 for asset in ('BTCUSDT','ETHUSDT'):
  prefix=f'data/option/daily/EOHSummary/{asset}/'
  for host in ['s3-ap-northeast-1.amazonaws.com/data.binance.vision','data.binance.vision.s3.amazonaws.com','s3-ap-northeast-1.amazonaws.com/data.binance.vision']:
   url='https://'+host+'/?'+P.urlencode({'delimiter':'/','prefix':prefix})
   try:
    data=U.urlopen(url,timeout=18).read()
    root=E.fromstring(data);files=[i.text.split('/')[-1] for i in root.findall('.//{*}Key') if i.text.endswith('.zip')]
    if not files:continue
    (D/(asset+'.xml')).write_bytes(data)
    row=[asset,url,root.findtext('{*}IsTruncated')=='false',len(files),min(files),max(files),sum('-2024-' in i for i in files),sum('-2025-' in i for i in files)]
    w.writerow(row);print(row,flush=True);break
   except Exception as e: print(url,e,flush=True)
