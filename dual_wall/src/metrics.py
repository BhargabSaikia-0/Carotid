import numpy as np
from scipy.ndimage import binary_erosion,distance_transform_edt


def binary_metrics(pred,gt,spacing=None,tolerance=1.,valid=None):
    a,b=np.asarray(pred,bool),np.asarray(gt,bool)
    if a.shape!=b.shape or a.ndim not in (2,3):
        raise ValueError('Expected equal 2D or 3D arrays')
    sp=np.asarray(spacing if spacing is not None else [1]*a.ndim,float)
    if sp.shape!=(a.ndim,) or not np.isfinite(sp).all() or min(sp)<=0 or not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('Invalid units')
    if valid is not None:
        if valid.shape!=a.shape or not valid.any():
            raise ValueError('Invalid evaluation domain')
        a,b=a&valid,b&valid
    both=not (a|b).any()
    i=(a&b).sum()
    out=dict(unit='px' if spacing is None else 'mm', tolerance=tolerance,
             dice=1. if both else 2*i/(a.sum()+b.sum()),
             iou=1. if both else i/(a|b).sum(),
             assd=np.nan,hd95=np.nan,surface_dice=float(both),
             empty='both' if both else 'prediction' if not a.any() else 'reference' if not b.any() else 'none')
    if not a.any() or not b.any():
        return out

    def surface(m):
        # Do not invent surfaces against unlabeled columns.
        return m & ~binary_erosion(m if valid is None else m|~valid)

    sa,sb=surface(a),surface(b)
    if not sa.any() or not sb.any():
        out['surface_dice']=np.nan
        return out
    ab=distance_transform_edt(~sb,sampling=sp)[sa]
    ba=distance_transform_edt(~sa,sampling=sp)[sb]
    d=np.concatenate([ab,ba])
    out.update(assd=d.mean(),hd95=max(np.percentile(ab,95),np.percentile(ba,95)),
               surface_dice=(d<=tolerance).mean())
    return out

