"""Family and point-selected switch counts from I* and II at the three requested kappa values."""
import numpy as np,csv
from pathlib import Path
ref=list(csv.DictReader(open('reference/compare_table7.csv')))
rows=[]
for r in ref:
    a=r['asset'];k=float(r['k']);line=[a,k]
    for ver in ['I*','II']:
        switches=worse=0
        for dt in ['0701','0715','0729','0812','0826','1007']:
            key=a+dt
            def get(tag):
                if ver=='II':
                    z=np.load(f'hourly/{key}_{tag}.npz');x=z['stats'];n=z['n']
                else:
                    z=np.load(f'variants/order_rvgap/{key}_1.npz');x=z[tag+'_grid'];n=z[tag+'_n']
                c,s,f=x.sum(-1).T/n.sum()
                return c,np.sqrt(s),f
            c,risk,f=get('val')
            b=np.where(f<=.1,c+.05*risk,np.inf)[17:31].argmin()+17
            j=np.where(f<=.1,c+k*risk,np.inf).argmin()
            if c[j]+k*risk[j]>=c[b]+k*risk[b]:j=b
            ct,rt,ft=get('test')
            loss=ct[j]-ct[b]+k*(rt[j]-rt[b])
            switches+=int(j!=b);worse+=int(loss>0)
        line.extend([r['v1_map' if ver=='I*' else 'v2_map'],f'{switches}/{worse}'])
    assert line[-2]==line[-1]
    rows.append(line)
    print(line)
with Path('results/point_counts.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['asset','k','historic_I','reconstructed_Istar','reference_II','replay_II']);w.writerows(rows)
