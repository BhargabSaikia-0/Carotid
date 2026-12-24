import argparse,sys,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.datasets import manifest,load
from src.display import save_panels
from src.io import volume

p=argparse.ArgumentParser()
p.add_argument('--task',choices=['segthy','cubs'],required=True)
p.add_argument('--manifest',required=True)
p.add_argument('--out',required=True,type=Path)
a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
failed=0
with (a.out/'checks.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['case','shape','spacing','foreground','ignored','axis2_index','affine_mm','label_values','error'])
    for r in manifest(a.manifest):
        key=r['case_id']
        try:
            x,y,sp=load(r,a.task)
            mask=y==1
            rgb=np.repeat(x[...,None],3,-1)
            rgb[mask]=.45*rgb[mask]+[0,.55,.35]
            affine=ids=''
            if x.ndim==3:
                label,affine,_=volume(r['label'])
                ids=np.unique(label)
            z=save_panels(a.out/(key+'.png'),{'Scan':x,'Expert':mask,'Overlay':rgb,'Valid domain':y>=0},mask)
            writer.writerow([key,x.shape,sp,mask.sum(),(y<0).sum(),z,affine,ids,''])
        except Exception as e:
            failed+=1
            writer.writerow([key,'','','','','','','',str(e)])
            print(key,e)
sys.exit(int(failed>0))
