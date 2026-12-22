"""Export sufficient statistics for the point estimates. Run after market or full."""
import csv
from pathlib import Path
import numpy as np

def compact(root, target):
    with target.open('w',newline='',encoding='utf-8') as fp:
        out=csv.writer(fp,lineterminator='\n')
        out.writerow('window path stage hours steps id cost sse trades'.split())
        for f in sorted((root/'hourly').glob('*_test.npz')):
            key=f.stem.split('_')[0]
            with np.load(root/f'variants/order_rvgap/{key}_1.npz') as star:
                for stage in ['val','test']:
                    with np.load(root/f'hourly/{key}_{stage}.npz') as main:
                        for k in ['n','time']:
                            assert np.array_equal(main[k],star[stage+'_'+k])
                        n=int(main['n'].sum())
                        for tag,stats in [('I*',star[stage+'_grid']),('II',main['stats'])]:
                            assert stats.shape==(380,3,len(main['n']))
                            for i,(c,s,t) in enumerate(stats.sum(axis=2)):
                                assert t==int(t) and 0<=t<=n
                                out.writerow([key,tag,stage,stats.shape[2],n,i,float(c),float(s),int(t)])
if __name__=='__main__':
    import sys
    compact(Path(sys.argv[1]),Path(sys.argv[2]))
