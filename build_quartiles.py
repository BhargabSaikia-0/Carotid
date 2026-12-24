"""Rebuild the descriptive far-wall reference after changing the training set."""
import hashlib
import json
import numpy as np
from PIL import Image
from viewer import ROOT, SPLIT, cases, far_wall

if __name__ == "__main__":
    values = []
    for row in cases().values():
        dy = float(row["pixel_spacing_mm"].split(";")[0])
        if not np.isfinite(dy) or dy <= 0:
            raise ValueError("Invalid spacing")
        with Image.open(SPLIT.parent / row["image"]) as im:
            values.append(far_wall(row, im.size[::-1], dy)["mean"])
    lo, hi = np.percentile(values, [25, 75])
    ref = dict(count=len(values), q25=float(lo), q75=float(hi),
               split=hashlib.sha256(SPLIT.read_bytes()).hexdigest())
    print(ref)
    (ROOT/"configs/cubs_quartiles.json").write_text(json.dumps(ref, indent=2))
