"""Use the GitHub quote hedge exactly as supplied and pair hours in a second inference step."""
import runpy,sys,json
from pathlib import Path
import numpy as np
sys.argv=['hedge_quote_iv.py','base']
v=runpy.run_path('base/code/hedge_quote_iv.py')
helper=runpy.run_path('code/timeblock_tables123.py')
p,b,n=helper['boot_rmse_by_hour'](v['df'].time.to_numpy()[v['ok']],{k:x*x for k,x in v['pn'].items()})
assert all(abs(p[k]-v['res'][k]['rmse'])<1e-10 for k in p)
out={'steps':int(v['ok'].sum()),'hours':n,'clusters':int(v['G']),'point':p}
for x in ['BS','GB_GEO','RF_GEO']:
 out[x+'_minus_RF_MICRO']=[p[x]-p['RF_MICRO'],*helper['ci95'](b[x]-b['RF_MICRO'])]
Path('results').mkdir(exist_ok=True)
Path('results/quote_ci.json').write_text(json.dumps(out,indent=2))
print(out)
