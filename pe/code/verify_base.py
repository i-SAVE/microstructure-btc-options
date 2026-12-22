import json,sys,csv,math,hashlib
from pathlib import Path
out={}
def compare(a,b):
 z=[]
 def check(a,b):
  if isinstance(a,dict):
   assert a.keys()==b.keys()
   for k in a:check(a[k],b[k])
  elif isinstance(a,list):
   assert len(a)==len(b)
   for x,y in zip(a,b):check(x,y)
  elif isinstance(a,(int,float)) and not isinstance(a,bool):
   if math.isnan(a) and math.isnan(b):return
   z.append(abs(a-b))
  else:assert a==b
 check(a,b)
 return dict(n_numeric=len(z),max_abs_error=max(z,default=0),errors_above_1e_9=sum(d>1e-9 for d in z))
for file in sorted(Path('repo/data').glob('*.json')):
 out[file.name]=compare(json.load(open(file)),json.load(open('base/data/'+file.name)))
ci=json.load(open('base/data/timeblock_cis.json'))
out['timeblock_cis.json']=compare(json.load(open('original/timeblock_cis.json')),ci)
out['replicated_printed_tables123']=ci['exact_match']
out['table_values_matches']=Path('repo/supplementary/table_values.txt').read_text().strip()==Path('work/table_values.log').read_text().strip()
manifest=list(csv.DictReader(open('repo/data/input_manifest.csv')))
out['source_matches']=sum(hashlib.sha256((Path('raw')/Path(r['path']).name).read_bytes()).hexdigest()==r['sha256'] for r in manifest)
print(json.dumps(out,indent=2));Path('results/verification.json').write_text(json.dumps(out,indent=2))
if not (out['replicated_printed_tables123'] and out['table_values_matches'] and out['source_matches']==44):
 raise RuntimeError('Baseline verification failed. Inspect results/verification.json.')
for name,stats in out.items():
 if not isinstance(stats,dict):continue
 if name=='timeblock_cis.json':
  if stats['max_abs_error']>0.000231:raise RuntimeError('Deviation from original time block calculations exceeds the documented tolerance.')
 elif stats['errors_above_1e_9']:
  raise RuntimeError('Baseline mismatch in '+name)
