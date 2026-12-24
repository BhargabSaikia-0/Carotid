"""Generate unverified training-only proposals, with no changes to source data."""
import argparse,csv
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,uniform_filter1d
from PIL import Image,ImageDraw
from src.original import load
from src.io import read_array

from tracing import trace

def suggest(x,y,sp):
    if sp is None: raise ValueError('Need calibration')
    cols=np.flatnonzero((y==1).any(0))
    if len(cols)<2 or max(np.diff(cols))>1: raise ValueError('Gaps')
    bottom=(y[:,cols]==1).argmax(0)
    im=gaussian_filter(x[:,cols],(.09/sp[0],.22/sp[1]))
    rows=np.arange(len(im))[:,None]
    depth=(bottom-rows)*sp[0]
    n=max(2,round(.45/sp[0]))
    avg=uniform_filter1d(im,n,axis=0)
    above=np.roll(avg,n//2,axis=0)
    below=np.roll(avg,-n//2,axis=0)
    integral=np.vstack([np.zeros(len(cols)),im.cumsum(0)])
    darkness=(integral[bottom,np.arange(len(cols))]-integral[1:])/np.maximum(bottom-rows-1,1)
    valid=(depth>=2)&(depth<=12)&(rows>2*n)&(rows<len(im)-n)
    inner=trace(np.where(valid,above-below-.85*darkness,-np.inf))
    thick=(inner-rows)*sp[0]
    outer=trace(np.where((thick>=.25)&(thick<=2)&(rows>n),below-above,-np.inf))
    return cols,outer,inner

def render(x,y,proposal=None):
    rgb=np.repeat(x[...,None],3,-1)
    if proposal is not None:
        c,o,i=proposal
        r=np.arange(len(x))[:,None]
        z=rgb[:,c]
        u=(r>=o)&(r<=i)
        l=(r>i)&(r<(y[:,c]==1).argmax(0))
        z[u]=.52*z[u]+.48*np.array([1,.59,.12])
        z[l]=.84*z[l]+.16*np.array([.22,.6,1])
        rgb[:,c]=z
    rgb[y==1]=.5*rgb[y==1]+[0,.5,.3]
    scan=Image.fromarray((rgb*255).astype('uint8'))
    out=Image.new('RGB',(max(530,scan.width),scan.height+48),'#122337')
    out.paste(scan,(0,48))
    d=ImageDraw.Draw(out)
    d.text((10,5),'TRAINING PREVIEW   /   Unverified image-based suggestions',fill='white')
    d.text((10,25),'Orange: upper candidate    Blue: lumen candidate    Green: Manual-A1 far wall',fill='#b8dbe7')
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,default=Path('../data/cubs_split.csv'))
    p.add_argument('--out',type=Path,default=Path('proposals'))
    p.add_argument('--limit',type=int,default=10)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with a.manifest.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    count=0
    for row in rows:
        if row['split']!='train':continue
        if a.limit and count>=a.limit:break
        for k in ('image','li_contour','ma_contour'):
            row[k]=str((a.manifest.parent/row[k]).resolve())
        x,y,sp=load(row,'cubs')
        key=Path(row['image']).stem
        try:
            proposal=suggest(x,y,sp)
        except ValueError as exc:
            print(key,exc)
            continue
        render(x,y,proposal).save(a.out/(key+'.png'))
        c,o,i=proposal
        far=[np.interp(c,*read_array(row[k]).T) for k in ('li_contour','ma_contour')]
        np.savetxt(a.out/(key+'.csv'),np.column_stack([c,o,i,*far]),delimiter=',',
                   header='x,upper_outer,upper_inner,lower_inner,lower_outer',comments='',fmt='%.6f')
        count+=1
    print(count,'training proposals. No approved labels created.')

if __name__=='__main__':main()

