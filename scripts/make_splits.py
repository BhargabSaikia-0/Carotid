import argparse,csv,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.datasets import manifest

p=argparse.ArgumentParser()
p.add_argument('--manifest',required=True)
p.add_argument('--out',required=True)
p.add_argument('--seed',type=int,default=42)
a=p.parse_args()
rows=manifest(a.manifest,False)
if any(r.get('split') for r in rows):
    manifest(a.manifest)
else:
    ids=sorted({r['subject_id'].casefold() for r in rows})
    n=len(ids)
    if n<3:
        raise ValueError('Need at least three subjects')
    random.Random(a.seed).shuffle(ids)
    t,v=max(1,round(.2*n)),max(1,round(.15*n))
    assignment={s:'test' if i<t else 'val' if i<t+v else 'train' for i,s in enumerate(ids)}
    for r in rows:
        r['split']=assignment[r['subject_id'].casefold()]
for r in rows:
    r.pop('_image_hash')
with open(a.out,'x',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print('Validated cases:',len(manifest(a.out)))


