"""Smallest ellipsoid incidence angle (degrees) of a scene, for the low-incidence switch.

  python inc_min.py <incidence_angle.tif> <out.txt>
Valid pixels: 0 < angle < 90 (fill values such as 0 or 3.4e38 are ignored). Read at up to ~2000 px a side.
Writes the minimum with one decimal to out.txt.
"""
import sys
import numpy as np, rasterio

src, out = sys.argv[1], sys.argv[2]
with rasterio.open(src) as r:
    k = max(1, int(max(r.height, r.width) / 2000))
    a = r.read(1, out_shape=(max(1, r.height // k), max(1, r.width // k))).astype("float64")
a = a[np.isfinite(a) & (a > 0) & (a < 90)]
if a.size == 0:
    sys.exit(f"no valid incidence angle in {src}")
open(out, "w").write(f"{a.min():.1f}\n")
print(f"incidence angle min {a.min():.1f} deg, p1 {np.percentile(a, 1):.1f}, max {a.max():.1f} ({src})")
