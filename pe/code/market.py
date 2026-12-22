"""Re-estimate revised variance components for every validation window."""
from pathlib import Path
import numpy as np,time,json
from engine import analyze
out=Path('regular');out.mkdir(exist_ok=True)
keys=[a+s for a in ('BTC','ETH') for s in ('0701','0715','0729','0812','0826','1007')]
def run():
 for key in keys:
    start=time.time()
    with np.load('hourly/'+key+'_val.npz') as v:
        assert len(v['stats'])==380
        d=analyze(v['stats'],v['n'],v['time'],np.arange(17,31),1999,12,np.random.default_rng(42))
    a=np.load('bounds/'+key+'.npz')
    # The unprotected M1, recalculated independently as the third score, is an audit control.
    for field in ('C','R','F','V0','V1','sf0','sf1'):
        assert np.allclose(d[field],a[field],rtol=1e-7,atol=1.01e-10 if field.startswith('sf') else 1e-11),field
    assert np.isclose(d['q'][2],float(a['q1']),rtol=2e-6),(key,d['q'],a['q1'])
    assert np.isfinite(d['mx']).all() and (d['q']>0).all()
    assert not np.any(d['okf']&(d['F']==0))
    np.savez_compressed(out/(key+'.npz'),**d)
    print(key,'q0screen, qr, q1',d['q'],'supported F,D',d['okf'].sum(),d['ok'].sum(),'zero replicas',d['zeros'],'sec',round(time.time()-start,1),flush=True)
 assert {p.stem for p in out.glob('*.npz')}==set(keys)
if __name__=='__main__':run()
