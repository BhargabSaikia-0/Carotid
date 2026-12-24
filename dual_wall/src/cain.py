"""CAIN-only utilities. Input arrays must already share a verified physical grid."""
import numpy as np
from .metrics import binary_metrics


def classes(lib,mab):
    if lib.shape!=mab.shape or lib.ndim!=3 or not all(np.isin(x,[0,1]).all() for x in (lib,mab)):
        raise ValueError('Expected nested binary 3D regions')
    if np.any(lib>mab):
        raise ValueError('LIB outside MAB')
    return mab.astype(np.uint8)+lib.astype(np.uint8)


def evaluate(pred,gt,spacing_mm):
    if spacing_mm is None or pred.ndim!=3 or not all(np.isin(x,[0,1,2]).all() for x in (pred,gt)):
        raise ValueError('Require calibrated CAIN classes')
    return dict(lib=binary_metrics(pred==2,gt==2,spacing_mm),
                mab=binary_metrics(pred>0,gt>0,spacing_mm),
                vwv_error_mm3=((pred==1).sum()-(gt==1).sum())*np.prod(spacing_mm))

