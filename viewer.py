"""Read-only image-based lumen edge preview. Far-wall reference measurements use CUBS contours."""
import base64
import hashlib
import json
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter1d
from dual_wall.tracing import trace
from src.preprocess import normalize_image

ROOT = Path(__file__).resolve().parent
SPLIT = ROOT / "data/cubs_split.csv"


def cases():
    if not SPLIT.is_file():
        return {}
    with SPLIT.open(encoding="utf-8-sig") as f:
        return {r["case_id"]: r for r in csv.DictReader(f) if r["split"] == "train"}


def edges(image, spacing, seed=None):
    dy, dx = spacing
    h, w = image.shape
    cols = np.arange(round(.18*w), round(.82*w))
    im = gaussian_filter(image[:, cols], (.10/dy, .30/dx))
    n = max(2, round(.45/dy))
    avg = uniform_filter1d(im, n, axis=0)
    gradient = np.roll(avg, -n//2, axis=0) - np.roll(avg, n//2, axis=0)
    # Choose a dark central interval bounded by opposing intensity transitions.
    a, b = np.ogrid[:h, :h]
    gap = (b-a)*dy
    valid = (a > max(n, .12*h)) & (b < min(h-n, .86*h)) & (gap >= 2) & (gap <= 12)
    if seed is not None:
        valid &= (a < seed) & (b > seed)
    profile = im.mean(axis=1)
    integral = np.r_[0., profile.cumsum()]
    dark = (integral[b]-integral[a])/np.maximum(1,b-a)
    g = gradient.mean(axis=1)
    score = g[b]-g[a] - 1.35*dark - .35*abs((a+b)/(2*h)-.48)
    if not valid.any():
        raise ValueError("Click inside the lumen closer to the middle of the scan.")
    top, bottom = np.unravel_index(np.where(valid, score, -np.inf).argmax(), score.shape)
    rows = np.arange(h)[:, None]
    center = (top+bottom)/2 if seed is None else seed
    def follow(start, sign):
        distance = abs(rows-start)*dy
        allowed = (distance <= 2.5) & ((rows-center)*sign > 0) & (rows > n) & (rows < h-n)
        return trace(np.where(allowed, sign*gradient - .10*distance, -np.inf))
    upper, lower = follow(top, -1), follow(bottom, 1)
    if min(-gradient[upper,np.arange(len(cols))].mean(),
           gradient[lower,np.arange(len(cols))].mean()) < .045:
        raise ValueError("Weak edge contrast. Try clicking inside the lumen or select another scan.")
    return np.column_stack((cols, upper, lower))


def wall_summary(cols, inner, outer, dy):
    delta = np.abs(outer-inner)*dy
    return dict(mean=float(delta.mean()), median=float(np.median(delta)),
                points=np.column_stack((cols,inner,outer)).tolist())


def far_wall(row, shape, dy):
    if row.get("coordinates") != "xy0_far":
        raise ValueError("Missing far-wall reference")
    curves = []
    for key in ("li_contour", "ma_contour"):
        path = (SPLIT.parent / row[key]).resolve()
        if SPLIT.parent.resolve() not in path.parents or path.suffix.lower() != ".txt":
            raise ValueError("Invalid reference path")
        pts = np.loadtxt(path, ndmin=2)
        if pts.shape[1]!=2 or len(pts)<2 or not np.isfinite(pts).all():
            raise ValueError("Invalid reference")
        if pts[0,0]>pts[-1,0]:
            pts = pts[::-1]
        if (np.diff(pts[:,0])<=0).any() or (pts<0).any() or (pts>=shape[::-1]).any():
            raise ValueError("Invalid coordinates")
        curves.append(pts)
    cols = np.arange(np.ceil(max(c[0,0] for c in curves)), np.floor(min(c[-1,0] for c in curves))+1)
    li, ma = [np.interp(cols, *c.T) for c in curves]
    if len(cols)<2 or (ma<=li).any():
        raise ValueError("Check far-wall contour order")
    return wall_summary(cols, li, ma, dy)


def near_wall(x, sp, lines):
    # Experimental opposite-polarity edge search, following the lumen contour.
    dy, dx = sp
    cols, inner = lines[:,:2].T
    im = gaussian_filter(x[:,cols], (.08/dy, .22/dx))
    n = max(1, round(.16/dy))
    contrast = np.roll(im,-n,axis=0)-np.roll(im,n,axis=0)
    rows = np.arange(len(im))[:,None]
    distance = (inner-rows)*dy
    valid = (distance>=.25)&(distance<=2)&(rows>=n)&(rows+n<inner)
    outer = trace(np.where(valid,contrast,-np.inf))
    strong = contrast[outer,np.arange(len(cols))] >= .06
    if strong.mean()<.5:
        raise ValueError("Insufficient upper-wall contrast")
    return wall_summary(cols[strong], inner[strong], outer[strong], dy)


def cohort_band(mean):
    try:
        ref = json.loads((ROOT/"configs/cubs_quartiles.json").read_text())
        if ref["split"] != hashlib.sha256(SPLIT.read_bytes()).hexdigest():
            return None
        lo, hi = ref["q25"], ref["q75"]
        if not 0 < lo < hi or not np.isfinite(mean):
            return None
        label = "Bottom 25%" if mean < lo else "Top 25%" if mean > hi else "Middle 50%"
        return dict(label=label, low=lo, high=hi, count=ref["count"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def preview(row, seed=None):
    path = (SPLIT.parent / row["image"]).resolve()
    if SPLIT.parent.resolve() not in path.parents:
        raise ValueError("Expected a local CUBS image.")
    with Image.open(path) as scan:
        x = normalize_image(scan.convert("L"))
    sp = list(map(float, row["pixel_spacing_mm"].split(";")))
    if len(sp)==1:
        sp *= 2
    if len(sp)!=2 or min(sp)<=0 or not np.isfinite(sp).all():
        raise ValueError("Check image calibration.")
    buf = io.BytesIO()
    Image.fromarray((255*x).astype("uint8")).save(buf, format="PNG")
    result = dict(image=base64.b64encode(buf.getvalue()).decode(), spacing=sp)
    try:
        result["lower"] = far_wall(row, x.shape, sp[0])
        result["band"] = cohort_band(result["lower"]["mean"])
    except (ValueError, OSError, KeyError):
        result["lower"] = None
    try:
        lines = edges(x, sp, seed)
        result["edges"] = lines.tolist()
        try:
            result["upper"] = near_wall(x, sp, lines)
        except ValueError:
            result["upper"] = None
    except ValueError as exc:
        result["warning"] = str(exc)
    return result
