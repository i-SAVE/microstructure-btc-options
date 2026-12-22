"""Integrity of the two-asset market snapshot. Optional retrieval from public source."""
import sys,hashlib,csv,zipfile,json,urllib.request,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path('raw');P.mkdir(exist_ok=True)
manifest=list(csv.DictReader(open('inputs.csv')))
wanted={r['name']:r for r in manifest if r['sha256']}
assert len(wanted)==306 and len(manifest)==330
def one(row):
    name=row['name'];f=P/name;assert f.parent==P
    if not f.exists() and '--fetch' in sys.argv:
        assert row['url'].startswith('https://data.binance.vision/data/')
        with urllib.request.urlopen(row['url'],timeout=90) as s:body=s.read()
        assert hashlib.sha256(body).hexdigest()==row['sha256']
        f.write_bytes(body)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256'],name
    assert zipfile.is_zipfile(f)
with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(one,wanted.values()))
assert set(p.name for p in P.glob('*.zip'))==set(wanted)
print('306/306 market archives OK; excluded 24 previously unavailable daily files')
original=json.load(open('reference/github_blobs.json'))
for r in original:
    data=(Path('repo')/r['path']).read_bytes()
    assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==r['expected'],r['path']
print(len(original),'Git blobs checked against the saved GitHub inventory')
