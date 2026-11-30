"""Desert flood pixels that need S1 coherence (input of S1_download/find_bursts.py).

  python desert_candidates.py <Morph_no_coh.tif> <post/<S1_NAME>_desert.tif> <out candidates.tif>

1 where RAPID flood (classes 2-5) lies in the desert mask written by apply_masks.py
(--desert-out: desert raster AND WorldCover 60), else 0. Prints "CANDIDATES <n>".
"""
import sys

import numpy as np
import rasterio

morph, desert, out = sys.argv[1:4]
with rasterio.open(morph) as m, rasterio.open(desert) as d:
    assert m.shape == d.shape and m.transform == d.transform, "grids differ"
    cand = np.isin(m.read(1), (2, 3, 4, 5)) & (d.read(1) == 1)
    profile = m.profile.copy()
profile.update(dtype="uint8", nodata=None, compress="deflate", tiled=True,
               blockxsize=256, blockysize=256)
with rasterio.open(out, "w", **profile) as dst:
    dst.write(cand.astype(np.uint8), 1)
print(f"CANDIDATES {int(cand.sum())}")
