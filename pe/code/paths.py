"""Cross-check row alignment in both implementations and record unambiguous fit-order fingerprints."""
import pandas as pd,numpy as np,hashlib
from pathlib import Path
out=[]
def digest(x):
    # Positional order matters. Standardize the serialized key, not the prediction.
    return hashlib.sha256(x[['symbol','time']].to_csv(index=False,date_format='%Y-%m-%dT%H:%M:%SZ',lineterminator='\n').encode()).hexdigest()
for asset in ('BTC','ETH'):
    df=pd.read_parquet(asset+'/data/panel.parquet')
    calendar=pd.read_csv(asset+'/calendar.csv')
    for day in calendar.query('used').start:
        t=pd.Timestamp(day);key=asset+t.strftime('%m%d');v=t-pd.Timedelta('14D')
        train=df.loc[(df.time>=v-pd.Timedelta('42D'))&(df.time<v),['symbol','time']]
        a=digest(train);b=digest(train.sort_values(['symbol','time']));assert a!=b
        source=Path('fits')/(key+'.parquet');p=pd.read_parquet(source)
        other=Path('variants/order_rvgap')/(key+'_1.parquet');s=pd.read_parquet(other)
        assert not s.duplicated(['symbol','time']).any()
        assert p[['symbol','time']].equals(s[['symbol','time']])
        assert np.isfinite(s.iv1).all() and (s.iv1>0).all()
        test=(p.stage=='test')
        for label,mask in [('val',~test),('test',test)]:
            x=p[mask];y=s[mask]
            assert digest(x)==digest(y)
            out.append((key,label,len(train),a,b,len(x),digest(x),hashlib.sha256(source.read_bytes()).hexdigest(),hashlib.sha256(other.read_bytes()).hexdigest(),(x.iv1-y.iv1).abs().mean()))
assert len(out)==24
pd.DataFrame(out,columns='key stage ntrain train_II train_Istar n_eval eval_keys sha256_fit_II sha256_fit_Istar mean_abs_IVdiff'.split()).to_csv('results/path_audit.csv',index=False)
print('All 24 evaluation row sequences agree, training order differs in all 12 windows')
