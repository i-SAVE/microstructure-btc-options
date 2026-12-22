from pathlib import Path
import pandas as pd,zipfile,subprocess,sys,shutil,csv,hashlib
for row in csv.DictReader(open('repo/data/input_manifest.csv')):
 p=Path('raw')/Path(row['path']).name
 assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
print('44/44 SHA256 match',flush=True)
for stage,a in [('base','BTC'),('BTC','BTC'),('ETH','ETH')]:
 out=Path(stage);opt=out/'binance/sepoct'; spot=out/'binance/spot'
 for folder in [opt,spot,out/'data']: folder.mkdir(exist_ok=True,parents=True)
 for f in Path('raw').glob(a+'USDT-*.zip'):
  if 'EOHSummary' in f.name:
   if stage=='base' and f.name[-14:-4]<'2023-09-01':continue
   loc=opt/f.name
   if not loc.exists():loc.symlink_to(f.resolve())
  else:
   if stage=='base' and f.name[-11:-4]<'2023-08':continue
   with zipfile.ZipFile(f) as z:
    body=z.read(f.stem+'.csv')
    (spot/(f.stem+'.csv')).write_bytes(body)
 code=Path('repo/code/data_prep.py').read_text().replace('BTCUSDT',a+'USDT')
 (out/'data_prep.py').write_text(code)
 subprocess.run([sys.executable,str(out/'data_prep.py'),stage],check=True)
 if stage=='base':
  shutil.copyfile('repo/data/spot_spread.parquet','base/data/spot_spread.parquet')
  if not Path('base/code').exists():shutil.copytree('repo/code','base/code')
  if not Path('base/data_orig').exists():shutil.copytree('repo/data','base/data_orig')
