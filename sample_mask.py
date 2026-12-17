"""Ocean mask for RAPID's initial water sample, used only with the low-incidence switch.

RAPID_SAMPLE_MASK = auto (default): low-incidence switch -> "all" when the scene's smallest ellipsoid
                           incidence angle (RAPID_INC_MIN, written by run_scenes.sh) is below INC_SWITCH_DEG,
                           otherwise "old"; "old" too when the angle is unknown
                    old : RAPID's ocean mask as before
                    sel : new mask in window selection only (select_water_tiles)          = test method b
                    all : new mask also in the per-window GMM and in the sample pixels   = test method c
The -11 dB window median cap (Binary_classification.py) follows the same switch: on only when mode() != "old".
New mask (seeds and growth as Xinyi's --strictSample, distance bound from our test):
    seeds  = RAPID's ocean mask (0.1 deg grid resampled onto the SAR grid)
    water  = JRC occurrence 1..100  or  WorldCover / LCC 80 (permanent water)
    grown  = water pixels 8-connected to the seeds, counting only water within GROW_KM of the seeds
    mask   = seeds | grown
Morphology and the windy statistics keep the old ocean mask.
"""
import os
import numpy as np, rasterio
from scipy import ndimage

GROW_KM = 10.0
CODE_PW = 80
INC_SWITCH_DEG = 20.0
_reported = False


def inc_min():
    v = os.environ.get("RAPID_INC_MIN", "").strip()
    try:
        return float(v) if v else None
    except ValueError:
        return None


def mode():
    global _reported
    m = os.environ.get("RAPID_SAMPLE_MASK", "auto").strip().lower()
    if m not in ("auto", "old", "sel", "all"):
        raise ValueError(f"RAPID_SAMPLE_MASK must be auto, old, sel or all, not {m!r}")
    if m == "auto":
        a = inc_min()
        m = "all" if (a is not None and a < INC_SWITCH_DEG) else "old"
        if not _reported:
            why = "unknown" if a is None else f"{a:g} deg"
            print(f"[sample_mask] low-incidence switch: smallest incidence angle {why} "
                  f"(switch < {INC_SWITCH_DEG:g} deg) -> {'ON (new sampling mask + median cap)' if m == 'all' else 'off'}",
                  flush=True)
            _reported = True
    return m


def build(ref_path, old_ocean, occ, lcc):
    """All numpy arrays on the SAR grid; returns the bool sampling mask."""
    with rasterio.open(ref_path) as r:
        H, T, crs = r.height, r.transform, r.crs
    if crs.is_geographic:
        px_km = np.sqrt(abs(T.a * T.e) * 111.32 * 110.57 * np.cos(np.radians(T.f + T.e * H / 2)))
    else:
        px_km = abs(T.a) / 1000.0
    seed = old_ocean == 1
    if not seed.any():
        print("[sample_mask] no ocean in the scene: sampling mask = RAPID ocean mask (empty)", flush=True)
        return seed
    water = ((occ > 0) & (occ <= 100)) | (lcc == CODE_PW)
    near = ndimage.distance_transform_edt(~seed) * px_km <= GROW_KM
    cand = water & near & ~seed
    del near
    lab, _ = ndimage.label(cand | seed, structure=np.ones((3, 3), bool))
    keep = np.unique(lab[seed]); keep = keep[keep > 0]
    grown = np.isin(lab, keep) & ~seed
    del lab
    new = seed | grown
    print(f"[sample_mask] mode={mode()} ocean px={int(seed.sum())} water px={int(water.sum())} "
          f"grown (water connected to ocean, <= {GROW_KM:g} km) px={int(grown.sum())} new mask px={int(new.sum())}",
          flush=True)
    return new
