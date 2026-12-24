import numpy as np


def normalize_image(x):
    x = np.asarray(x, np.float32)
    if not np.isfinite(x).all() or min(x.shape)<2:
        raise ValueError('Nonfinite or degenerate image')
    lo,hi = np.percentile(x,[1,99])
    if hi<=lo:
        lo,hi = x.min(),x.max()
    if hi<=lo:
        raise ValueError('Flat image')
    return np.clip((x-lo)/(hi-lo),0,1).astype(np.float32)


def wall(li,ma,shape):
    """Far wall in verified zero-based x,y coordinates. Unknown columns are ignored."""
    h,w = shape
    curves = []
    for p in (li,ma):
        if p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all():
            raise ValueError('Expected finite Nx2 vertices')
        if p[0,0]>p[-1,0]:
            p=p[::-1]
        if (p<0).any() or (p>[w-1,h-1]).any() or (np.diff(p[:,0])<=0).any():
            raise ValueError('Invalid x,y extent or order')
        curves.append(p)
    a,b=curves
    left=max(a[0,0],b[0,0])
    right=min(a[-1,0],b[-1,0])
    cols=np.arange(np.ceil(left),np.floor(right)+1,dtype=int)
    knots=np.unique(np.r_[cols,a[:,0],b[:,0]])
    knots=knots[(knots>=left)&(knots<=right)]
    if len(cols)<2 or np.any(np.interp(knots,*a.T)>=np.interp(knots,*b.T)):
        raise ValueError('Disjoint, touching or crossed LI/MA')
    y=np.full(shape,-100,np.int64)
    rows=np.arange(h)[:,None]
    y[:,cols]=(rows>=np.interp(cols,*a.T)) & (rows<=np.interp(cols,*b.T))
    return y

