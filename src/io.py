from pathlib import Path
import numpy as np
from PIL import Image


def read_array(path):
    p = Path(path)
    if p.suffix == '.npy':
        return np.load(p, allow_pickle=False)
    if p.suffix in ('.csv', '.txt'):
        return np.loadtxt(p, delimiter=',' if p.suffix == '.csv' else None)
    with Image.open(p) as im:
        if im.n_frames != 1 or im.mode not in ('1','L','I','I;16','F','RGB'):
            raise ValueError('Expected single grayscale or RGB raster')
        return np.array(im)


def volume(path):
    if str(path).endswith('.npz'):
        with np.load(path, allow_pickle=False) as d:
            x, a = d['data'], d['affine_mm']
    else:
        import nibabel as nib
        v = nib.load(str(path))
        if v.header.get_xyzt_units()[0] != 'mm':
            raise ValueError('Verify NIfTI spatial units in mm')
        q, qc = v.get_qform(coded=True)
        s, sc = v.get_sform(coded=True)
        if not (qc or sc) or (qc and sc and not np.allclose(q,s,atol=1e-4,rtol=0)):
            raise ValueError('Missing or conflicting NIfTI spatial transform')
        x, a = np.asarray(v.dataobj), v.affine
        if not np.allclose(v.header.get_zooms()[:3], nib.affines.voxel_sizes(a)):
            raise ValueError('Header and affine spacing disagree')
    if x.ndim != 3 or not np.isfinite(x).all() or a.shape != (4,4) or not np.isfinite(a).all():
        raise ValueError('Invalid volume or affine')
    sp = np.linalg.norm(a[:3,:3], axis=0)
    if not np.allclose(a[3],[0,0,0,1]) or min(sp)<=0 or not np.allclose(
            (a[:3,:3]/sp).T @ (a[:3,:3]/sp), np.eye(3), atol=1e-5):
        raise ValueError('Invalid or sheared grid')
    return x, a, tuple(map(float,sp))

