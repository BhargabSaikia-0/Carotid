from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

def target(path,shape):
    with open(path,encoding='utf-8-sig') as f:
        if f.readline().strip()!='x,upper_outer,upper_inner,lower_inner,lower_outer':
            raise ValueError('Invalid contour header')
        pts=np.loadtxt(f,delimiter=',',ndmin=2)
    h,w=shape
    if pts.shape[1]!=5 or len(pts)<2 or not np.isfinite(pts).all():
        raise ValueError('Need at least two finite contour rows')
    x=pts[:,0]
    if np.any(np.diff(x)<=0) or x.min()<0 or x.max()>w-1 or pts[:,1:].min()<0 or pts[:,1:].max()>h-1:
        raise ValueError('Invalid contour grid')
    if np.any(np.diff(pts[:,1:],axis=1)<=0):
        raise ValueError('Crossing or unordered contours')
    col=np.arange(int(np.ceil(x.min())),int(np.floor(x.max()))+1)
    a,b,c,d=[np.interp(col,x,p) for p in pts[:,1:].T]
    r=np.arange(h)[:,None]
    y=np.full(shape,-100,np.int64)
    y[:,col]=np.select([(r>=a)&(r<=b),(r>b)&(r<c),(r>=c)&(r<=d)],[1,2,3],0)
    if len(col)<2 or any(not (y[:,col]==k).any(0).all() for k in (1,2,3)):
        raise ValueError('Missing class in reviewed span')
    return y

class FourLoss(torch.nn.Module):
    def forward(self,z,y):
        valid=y!=-100
        if not valid.any(): raise ValueError('No labeled pixels')
        p=z.softmax(1)[:,1:]*valid[:,None]
        t=F.one_hot(y.clamp_min(0),4).movedim(-1,1)[:,1:].float()
        axes=(2,3)
        dice=(2*(p*t).sum(axes)+1)/((p+t).sum(axes)+1)
        return .35*F.cross_entropy(z,y,ignore_index=-100)+.65*(1-dice.mean())
