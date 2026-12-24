"""Build a dual-wall manifest only from explicit review records and original split."""
import csv,argparse
from pathlib import Path
from src.datasets import manifest,load

def prepare(original,reviews,dest):
    with original.open(encoding='utf-8-sig') as f:
        cases={r['case_id']:r for r in csv.DictReader(f)}
    rows=[]
    with reviews.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            base=cases[r['case_id']]
            contour=(reviews.parent/r['contours']).resolve(strict=True)
            rows.append(dict(case_id=r['case_id'],subject_id=base['subject_id'],split=base['split'],
                image=str((original.parent/base['image']).resolve()),pixel_spacing_mm=base['pixel_spacing_mm'],
                modality='US',annotation='manual',expert=r['expert'],release=base['release'],
                source=r['source'],status=r['status'],contours=str(contour)))
    if not rows: raise ValueError('No expert reviews supplied')
    tmp=dest.with_suffix('.pending.csv')
    if dest.exists() or tmp.exists():raise FileExistsError(dest)
    with tmp.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    try:
        for r in manifest(tmp):load(r,'cubs')
        tmp.rename(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(len(rows),'verified records')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,default=Path('../data/cubs_split.csv'))
    p.add_argument('--reviews',type=Path,default=Path('reviews.csv'))
    p.add_argument('--out',type=Path,default=Path('dual.csv'))
    a=p.parse_args()
    prepare(a.manifest,a.reviews,a.out)
