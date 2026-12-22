"""Strict, cross-directory numerical checks of all generated tables for each run mode."""
import pandas as pd,numpy as np,sys,json
from pathlib import Path
mode=sys.argv[1];ref=Path(sys.argv[2])/'results';got=Path('results')
groups={
'market':['decisions','pooled','calibration','factor_choices','revised_decisions','revised_pooled','revised_quantiles','bridge','reconstructed_factor','point_counts']+[a+'_order_rvgap_'+t for a in ('BTC','ETH') for t in ('windows','decomposition','pooled')],
'sim':['coverage_v5','constrained_power','coverage_external','power_external'],
'cost':['stress_choices','stress_windows','stress_costs','panel_check','lag_counts']}
items={'quick':['market','sim'],'sim':['sim'],'market':['market','cost'],'recalibrate':['market'],'cost':['cost'],'full':['market','sim','cost']}[mode]
files=[n for k in items for n in groups[k]]
if mode in ('market','full'): files.append('rolling')
if mode in ('quick','full') and (ref/'hd_decisions.csv').exists():files+=['hd_decisions']
if mode in ('sim','full'):
    assert (got/'hd_check.csv').exists()
    files += ['continuous','discrete','stress','calibration_train','large','positive','hd_cal','hd_check']
for f in files:
    a=pd.read_csv(got/(f+'.csv'));b=pd.read_csv(ref/(f+'.csv'))
    pd.testing.assert_frame_equal(a,b,check_dtype=False,rtol=3e-6,atol=2e-8,check_exact=False)
    print(f,len(a),'OK')
if 'market' in items:
    a=json.loads((got/'factor.json').read_text());b=json.loads((ref/'factor.json').read_text())
    assert set(a)==set(b)
    for k in a:
        assert set(a[k])==set(b[k])
        for j in a[k]:np.testing.assert_allclose(a[k][j],b[k][j],rtol=1.e-7,atol=1.e-8)
    print('factor.json OK')
print('ALL',mode,len(files),'CSV files OK')
