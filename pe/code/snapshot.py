"""Materialize the archived BTC baseline in a fresh calculation directory."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

p=Path(__file__).resolve().parents[1]
dst=Path(sys.argv[1])/'repo'
dst.mkdir()
for row in json.loads((p/'reference/github_blobs.json').read_text()):
    k=row['path']
    src=p.parent/k
    prior={'README.md':'README_BTC.md','.zenodo.json':'zenodo_BTC.json','CITATION.cff':'CITATION_BTC.cff'}
    if k in prior:
        src=p/'reference'/prior[k]
    if (p/'repo').is_dir():
        src=p/'repo'/k
    b=src.read_bytes()
    if hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()!=row['expected']:
        raise SystemExit(f'Unexpected baseline file {k}')
    (dst/k).parent.mkdir(exist_ok=True,parents=True)
    (dst/k).write_bytes(b)
print('BTC baseline has 28 matching files')
