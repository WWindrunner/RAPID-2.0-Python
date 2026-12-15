"""Post-process of a RAPID result: desert mask (S1 coherence when available), coherent flood
patches (S1 coherence), whole-object compactness, then snow (S2) on the water that is left.

  python apply_masks.py <Morph_no_coh.tif> <OUT_RESULT.tif> [--desert VRT|wc60 [--coh COH.tif]]
                        [--snow SNOW.tif] [--snow-possible POSSIBLE.tif] [--vv Gamma0_VV.tif]
                        [--desert-out DESERT.tif] [--desert-corrected-out DESERT_CORR.tif]
                        [--quicklook PNG] [--quicklook-title TITLE]
                        [--no-coh-patch] [--coh-patch-th 0.75] [--coh-patch-min-km2 0.1]
                        [--coh-patch-min-cover 0.5] [--coh-patch-pct 25] [--coh-patch-classes 2,3,4,5]
                        [--post-compactness 0,1.2,1.6,2.0,2.4] [--no-post-compactness]

run_scenes.sh calls it without --coh (real-time result: result/<S1_NAME>_result.tif);
run_coherence.sh calls it again on the same Morph_no_coh.tif with --coh
(result/<S1_NAME>_coh_result.tif). With --vv the quicklook goes next to OUT_RESULT
(<S1_NAME>_result.tif -> <S1_NAME>_quicklook.png, _coh_result.tif -> _coh_quicklook.png).

Desert changes flood pixels (classes 2-5) only; snow changes non-ocean water pixels
(permanent water 1 and flood 2-5). The LIA/shadow exclusion is untouched.

Desert: desert raster > 0 (nearest onto the grid) AND ESA WorldCover class 60 (local
tiles from --worldcover-dir or RAPID_WORLDCOVER_DIR, missing tiles from the 2021 v200
download; else the 2020 v100 download); "wc60" uses class 60 alone as a stand-in.
A tile that does not exist (open ocean, HTTP 404) is skipped; a tile that cannot be checked
after retries is skipped too, with an ERROR line in the log. No tile at all -> no desert pixels.
Scenes across the 180 degree line are handled in two longitude pieces.
Decided by S1 coherence alone (coh_loss.py output: baseline, event, loss):
    event > TH_LOW                  -> 0
    event <= TH_LOW, loss >= TH_D   -> flood class kept
    otherwise, incl. no coherence   -> 200 undetermined
Without --coh (real-time result) every flood pixel in the desert mask is 200.
Coherent patches (only with --coh; right after desert, BEFORE snow; unless --no-coh-patch):
coherence decides first, so a patch it removes never gets a snow label. Pixels
of --coh-patch-classes (default flood 2-5; desert-undetermined 200 is not removed) are grouped
into 8-connected patches; permanent water and non-water separate patches and are never changed.
A patch is set to 0 (dry) only if
    percentile --coh-patch-pct (default 25) of its event coherence > --coh-patch-th (default 0.75)
    AND at least --coh-patch-min-cover of its pixels have coherence
    AND its area >= --coh-patch-min-km2 (default 0.1; coherence is coarser than the RAPID grid).
Patches without enough coherence are kept. Strict by design: it only deletes.
Whole-object compactness (always, unless --no-post-compactness): the RAPID morph check
repeated on what the desert / coherence steps left, same score and thresholds (objects =
8-connected water of classes 1-5, judged by their most reliable class; only 2-5 removed).
Snow (snow_latest_clear.py output: band 1 snow / age, band 2 age of the latest clear
view), decided by S2. Only a clear S2 view 1-5 days back (1 = S1 day) is affirmative:
    snow on it                -> 100   (permanent water and flood)
    no snow on it             -> flood label kept
Older or missing evidence, on permanent water and flood (classes 1-5 left by the steps above)
and only where --snow-possible says snow or ice is possible (GFS / ERA5 + DEM):
    snow, view 6-15 days old  -> 106   (affirmative snow: snow seen, view may be outdated)
    no snow, view 6-15 old    -> 116   (plausible snow: no snow seen, snow may have fallen since)
And on permanent water and flood:
    200   -> 250        (every S2 view in the window was cloud / cloud shadow)
Ocean (Natural Earth 10m, as in RAPID's getOceanMask) is not water here: the snow
step never touches it. With --snow-possible (snow_possible.py output: 2 m
temperature on the DEM, model snow depth and lake / sea ice at the S1 time),
snow labels go only where snow or ice is physically possible; a scene where it is possible
nowhere needs no S2 snow mask at all (--snow may then be left out).
"""
import argparse
import os
import re
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import rasterio
from osgeo import gdal
from rasterio.warp import transform_bounds
from scipy import ndimage

gdal.UseExceptions()
# retry transient HTTP errors while reading WorldCover / ocean data over the network
for _key, _value in (("GDAL_HTTP_MAX_RETRY", "3"), ("GDAL_HTTP_RETRY_DELAY", "5")):
    if _key not in os.environ:
        gdal.SetConfigOption(_key, _value)
TH_LOW, TH_D = 0.5, 0.25
FLOOD = (2, 3, 4, 5)
PERMANENT = 1
UNDETERMINED, ICE, ICE_RECENT_DAYS, SNOW_CLOUD = 200, 100, 5, 250
EARLY_SNOW, EARLY_CLEAR, WINDOW = 106, 116, 15
OCEAN_URL = "https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_ocean.zip"
OCEAN_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "rapid", "ne_10m_ocean")
WC_URL = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
          "v100/2020/map/ESA_WorldCover_10m_2020_v100_{}_Map.tif")
WC_URL_2021 = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
               "v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif")

parser = argparse.ArgumentParser()
parser.add_argument("morph", help="RAPID result, <S1_NAME>/rapid/Morph_no_coh.tif")
parser.add_argument("out", help="output result tif, e.g. <S1_NAME>/result/<S1_NAME>_result.tif")
parser.add_argument("--desert", help="desert raster (VRT) or wc60")
parser.add_argument("--coh", help="coh_loss.py output; without it desert flood -> 200")
parser.add_argument("--desert-out", help="write the desert mask used (1 desert, 0 not, 255 nodata)")
parser.add_argument("--desert-corrected-out",
                    help="desert mask after coherence (1 desert, 0 not desert incl. flood confirmed "
                         "by coherence, 200 undetermined, 255 nodata)")
parser.add_argument("--snow")
parser.add_argument("--ocean", help="ocean polygons; default Natural Earth 10m, "
                    "downloaded once to ~/.cache/rapid")
parser.add_argument("--snow-possible")
parser.add_argument("--worldcover-dir", default=os.environ.get("RAPID_WORLDCOVER_DIR"),
                    help="local ESA_WorldCover_10m_*_<tile>_Map.tif (default "
                         "RAPID_WORLDCOVER_DIR, as AncillaryData.py); else downloaded")
parser.add_argument("--no-coh-patch", action="store_true",
                    help="skip the coherent-patch rule (it runs whenever --coh is given)")
parser.add_argument("--coh-patch-th", type=float, default=0.75,
                    help="remove a patch whose event-coherence percentile exceeds this (default 0.75)")
parser.add_argument("--coh-patch-pct", type=float, default=25,
                    help="percentile of the patch's event coherence (default 25)")
parser.add_argument("--coh-patch-min-km2", type=float, default=0.1,
                    help="only patches at least this large are removed (default 0.1 km2)")
parser.add_argument("--post-compactness", default="0,1.2,1.6,2.0,2.4",
                    help="compactness thresholds of classes 1-5 for the whole-object check after the "
                         "desert / coherence steps (default as RAPID morph); only classes 2-5 are removed")
parser.add_argument("--no-post-compactness", action="store_true",
                    help="skip the whole-object compactness check")
parser.add_argument("--coh-patch-min-cover", type=float, default=0.5,
                    help="only patches with coherence on at least this fraction of their "
                         "pixels are removed (default 0.5)")
parser.add_argument("--coh-patch-classes", default="2,3,4,5",
                    help="classes grouped into patches (default flood 2,3,4,5; 200 is never removed)")
parser.add_argument("--vv", help="Gamma0 VV on the RAPID grid; with it, the quicklook PNG is drawn "
                    "from the result at the end (Quick_look.py: VV | VV + water 1-5 | VV + all classes)")
parser.add_argument("--quicklook", help="quicklook PNG (default: OUT with _result.tif -> _quicklook.png)")
parser.add_argument("--quicklook-title", help="quicklook title (default: map file name)")
args = parser.parse_args()
assert not args.coh or args.desert, "--coh needs --desert"
assert 0 <= args.coh_patch_pct <= 100, "--coh-patch-pct must be 0-100"
assert 0 <= args.coh_patch_min_cover <= 1, "--coh-patch-min-cover must be 0-1"
COH_PATCH_CLASSES = tuple(int(c) for c in args.coh_patch_classes.split(","))
assert not set(COH_PATCH_CLASSES) & {PERMANENT, ICE, SNOW_CLOUD, 255, 0} \
    and not set(COH_PATCH_CLASSES) & {EARLY_SNOW, EARLY_CLEAR}, \
    "--coh-patch-classes may not include non-water, permanent water, snow/ice/cloud or nodata"
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

with rasterio.open(args.morph) as src:
    res = src.read(1)
    profile = src.profile.copy()
    rows, cols = src.height, src.width
    crs_wkt, (w, s, e, n) = src.crs.to_wkt(), tuple(src.bounds)
    # the same box in degrees: the grid may be projected (e.g. UTM, bounds in metres)
    lon_w, lat_s, lon_e, lat_n = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
    geographic = src.crs.is_geographic


def lon_pieces(west, east):
    """Longitude ranges of the scene within -180..180. A scene across the 180 degree line comes
    as west > east (projected grid, e.g. UTM 60 / 1) or with an edge beyond +-180 (lat/lon
    grid); it is split into the part east of the line and the part west of it."""
    if west > east:
        return [(west, 180.0), (-180.0, east)]
    if east > 180:
        return [(west, 180.0), (-180.0, east - 360)]
    if west < -180:
        return [(west + 360, 180.0), (-180.0, east)]
    return [(west, east)]


LON_PIECES = lon_pieces(lon_w, lon_e)
# Global lat/lon layers (desert raster, WorldCover, ocean) use -180..180. A lat/lon grid that
# runs past +-180 is matched to them a second time, shifted by 360 degrees; the two results
# cover different parts of the grid and are combined. Projected grids are reprojected by GDAL.
GRID_SHIFTS = [0.0]
if geographic and e > 180:
    GRID_SHIFTS.append(-360.0)
if geographic and w < -180:
    GRID_SHIFTS.append(360.0)
if len(LON_PIECES) > 1:
    print(f"scene crosses the 180 degree line: longitude pieces {LON_PIECES}")
flood = np.isin(res, FLOOD)
out = res.copy()
print(f"RAPID flood px: {flood.sum()}")


def warp_to_grid(src, **kw):
    """gdal.Warp onto the RAPID grid (once per GRID_SHIFTS entry); returns the arrays."""
    return [gdal.Warp("", src, format="MEM", dstSRS=crs_wkt,
                      outputBounds=(w + sh, s, e + sh, n), width=cols, height=rows,
                      multithread=True, **kw).ReadAsArray()
            for sh in GRID_SHIFTS]


def desert_raster(path):
    found = np.zeros((rows, cols), bool)
    for arr in warp_to_grid(path, resampleAlg="near"):
        found |= (arr > 0) & (arr != 255)
    return found


def ocean_shp():
    if args.ocean:
        return args.ocean
    shp = os.path.join(OCEAN_CACHE, "ne_10m_ocean.shp")
    if not os.path.exists(shp):
        os.makedirs(OCEAN_CACHE, exist_ok=True)
        zip_path = os.path.join(OCEAN_CACHE, "ne_10m_ocean.zip")
        urllib.request.urlretrieve(OCEAN_URL, zip_path)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(OCEAN_CACHE)
    return shp


def ocean():
    sea = np.zeros((rows, cols), bool)
    t = profile["transform"]
    for i, (pw, pe) in enumerate(LON_PIECES):
        # clip the global layer to the scene first (1 degree margin): reprojecting the whole
        # globe onto a projected grid such as UTM fails ("point outside of projection domain")
        # and burns nothing
        box = [max(pw - 1, -180), max(lat_s - 1, -90), min(pe + 1, 180), min(lat_n + 1, 90)]
        clip = f"/vsimem/apply_masks_ocean_{i}.gpkg"
        gdal.VectorTranslate(clip, ocean_shp(), format="GPKG", spatFilter=box, clipSrc=box,
                             geometryType="PROMOTE_TO_MULTI")
        for sh in GRID_SHIFTS:
            ds = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal.GDT_Byte)
            ds.SetProjection(crs_wkt)
            ds.SetGeoTransform((t.c + sh, t.a, t.b, t.f, t.d, t.e))
            gdal.Rasterize(ds, clip, burnValues=[1], allTouched=False)
            sea |= ds.ReadAsArray() == 1
        gdal.Unlink(clip)
    return sea


TILE_RETRY_WAIT = (5, 15, 45)  # seconds before each retry of a WorldCover tile check


def tile_exists(path):
    """True if the WorldCover tile exists. ESA has no tile over open ocean (HTTP 404). Any
    other answer or a network error is retried; if it still fails, the tile is treated as
    missing too, with an ERROR line in the log (the desert check is then incomplete there)."""
    if not path.startswith("/vsicurl/"):
        return os.path.exists(path)
    url = path[len("/vsicurl/"):]
    problem = None
    for attempt in range(len(TILE_RETRY_WAIT) + 1):
        if attempt:
            time.sleep(TILE_RETRY_WAIT[attempt - 1])
        try:
            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60):
                return True
        except urllib.error.HTTPError as err:
            if err.code == 404:
                return False
            problem = f"HTTP {err.code}"
        except Exception as err:  # timeout, DNS or connection error
            problem = f"{type(err).__name__}: {err}"
    print(f"ERROR: WorldCover tile {url} could not be checked after {attempt + 1} tries "
          f"({problem}); treated as missing, so desert flood in this tile is NOT tested",
          flush=True)
    return False


def worldcover60():
    lats = range(int(np.floor(lat_s / 3) * 3), int(np.ceil(lat_n / 3) * 3), 3)
    tiles = []
    for pw, pe in LON_PIECES:
        tiles += [f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
                  for lat in lats
                  for lon in range(int(np.floor(pw / 3) * 3), int(np.ceil(pe / 3) * 3), 3)]
    if args.worldcover_dir:
        import glob
        paths = []
        for t in tiles:
            found = sorted(glob.glob(os.path.join(args.worldcover_dir,
                                                  f"ESA_WorldCover_10m_*_{t}_Map.tif")))
            # not local: same 2021 v200 tile from ESA
            paths.append(found[-1] if found else WC_URL_2021.format(t))
    else:
        paths = [WC_URL.format(t) for t in tiles]
    # open ocean has no tile at all
    n_listed = len(paths)
    paths = [p for p in paths if tile_exists(p)]
    print("WorldCover tiles:", paths)
    wc60 = np.zeros((rows, cols), bool)
    if not paths:
        print(f"no usable WorldCover tile ({n_listed} listed: missing over open ocean, or not "
              "checkable, see ERROR above): no desert pixels")
        return wc60
    try:
        for arr in warp_to_grid(paths, resampleAlg="mode", srcNodata=0, dstNodata=0):
            wc60 |= arr == 60
    except RuntimeError as err:  # tiles listed but unreadable (network failure while reading)
        print(f"ERROR: WorldCover tiles could not be read ({err}); desert flood is NOT tested "
              "in this scene", flush=True)
        wc60[:] = False
    return wc60


mask_profile = profile.copy()
mask_profile.update(compress="deflate", tiled=True, blockxsize=256, blockysize=256)

if args.desert:
    desert = worldcover60()
    print(f"WorldCover 60 px: {desert.sum()}")
    if args.desert != "wc60":
        desert &= desert_raster(args.desert)
        print(f"desert raster AND WorldCover 60 px: {desert.sum()}")
    if args.desert_out:
        with rasterio.open(args.desert_out, "w", **mask_profile) as dst:
            # 1 desert, 0 not, 255 outside the RAPID footprint
            dst.write(np.where(res == 255, 255, desert).astype(np.uint8), 1)
    cand = flood & desert
    if args.coh:
        with rasterio.open(args.coh) as src:
            event, loss = src.read(2), src.read(3)
        has = np.isfinite(event) & np.isfinite(loss)
        dry = cand & has & (event > TH_LOW)
        keep = cand & has & (event <= TH_LOW) & (loss >= TH_D)
        del event, loss
    else:  # real-time result: no coherence, every desert flood pixel is undetermined
        has = dry = keep = np.zeros_like(cand)
    undet = cand & ~dry & ~keep
    out[dry], out[undet] = 0, UNDETERMINED
    print(f"desert: {cand.sum()} flood px in mask -> 0: {dry.sum()}, kept: {keep.sum()}, "
          f"200: {undet.sum()} (no coherence: {(undet & ~has).sum()})")
    if args.desert_corrected_out:
        corrected = np.where(res == 255, 255, desert).astype(np.uint8)
        corrected[keep], corrected[undet] = 0, UNDETERMINED
        with rasterio.open(args.desert_corrected_out, "w", **mask_profile) as dst:
            # 1 desert, 0 not desert (incl. flood confirmed by coherence), 200 undetermined, 255 nodata
            dst.write(corrected, 1)
        del corrected
    flood &= ~dry
    del desert, cand, has, dry, keep, undet


def patch_area_km2(labels, n_patches):
    """Area of every labelled patch, from the pixel size (geographic CRS: per row)."""
    t = profile["transform"]
    if rasterio.crs.CRS.from_wkt(crs_wkt).is_geographic:
        lat = t.f + t.e * (np.arange(rows) + 0.5)
        row_km2 = abs(t.a * 111.32 * np.cos(np.radians(lat))) * abs(t.e * 110.57)
    else:
        row_km2 = np.full(rows, abs(t.a * t.e) / 1e6)
    area = np.zeros(n_patches + 1)
    for r0 in range(0, rows, 2048):
        block = labels[r0:r0 + 2048]
        weights = np.broadcast_to(row_km2[r0:r0 + 2048, None], block.shape)
        area += np.bincount(block.ravel(), weights=weights.ravel(), minlength=n_patches + 1)
    return area


if args.coh and not args.no_coh_patch:
    with rasterio.open(args.coh) as src:
        event = src.read(2)
    cand = np.isin(out, COH_PATCH_CLASSES)  # after desert, before snow: coherence decides first
    labels, n_patches = ndimage.label(cand, structure=np.ones((3, 3), bool))
    del cand
    size = np.bincount(labels.ravel(), minlength=n_patches + 1)
    has = (labels > 0) & np.isfinite(event)
    lab_v, val = labels[has], event[has]
    del has, event
    order = np.lexsort((val, lab_v))
    lab_v, val = lab_v[order], val[order]
    del order
    n_coh = np.bincount(lab_v, minlength=n_patches + 1)
    stat = np.full(n_patches + 1, np.nan, np.float32)
    if lab_v.size:
        starts = np.r_[0, np.flatnonzero(np.diff(lab_v)) + 1]
        count = np.diff(np.r_[starts, lab_v.size])
        ids = lab_v[starts]
        if args.coh_patch_pct == 50:
            stat[ids] = 0.5 * (val[starts + (count - 1) // 2] + val[starts + count // 2])
        else:
            stat[ids] = val[starts + np.floor((count - 1) * args.coh_patch_pct / 100).astype(int)]
    del lab_v, val
    area = patch_area_km2(labels, n_patches)
    enough = (n_coh >= args.coh_patch_min_cover * size) & (n_coh > 0)
    big = area >= args.coh_patch_min_km2
    remove = np.isfinite(stat) & (stat > args.coh_patch_th) & enough & big
    remove[0] = False
    removed = remove[labels]
    del labels
    print(f"coherent patches: {n_patches} patches of classes {COH_PATCH_CLASSES}, "
          f"{int((enough & big)[1:].sum())} testable (>= {args.coh_patch_min_km2} km2, "
          f"coherence on >= {args.coh_patch_min_cover:.0%}), "
          f"{int(remove.sum())} removed (p{args.coh_patch_pct:g} event coherence > "
          f"{args.coh_patch_th}): {removed.sum()} px, {area[remove].sum():.2f} km2 "
          f"of {area[1:].sum():.2f} km2")
    for c in COH_PATCH_CLASSES:
        if (k := (removed & (out == c)).sum()):
            print(f"  class {c} -> 0: {k} px")
    out[removed] = 0
    del removed, remove, stat, n_coh, size, area

if not args.no_post_compactness:
    # Whole-object compactness after the deletions (objects = 8-connected water of classes 1-5,
    # judged with the threshold of their most reliable class; class-1 objects are kept). Same
    # score as RAPID morph: area / 4-connected boundary pixels. Only classes 2-5 are removed.
    comp_th = np.asarray([float(x) for x in args.post_compactness.split(",")])
    water = (out >= 1) & (out <= 5)
    labels, n_obj = ndimage.label(water, structure=np.ones((3, 3), bool))
    if n_obj:
        area_px = np.bincount(labels.ravel(), minlength=n_obj + 1).astype(float)
        lab_w, cls_w = labels[water], out[water].astype(np.int32)
        min_class = np.full(n_obj + 1, 6, np.int32)
        for c in range(5, 0, -1):
            min_class[np.bincount(lab_w[cls_w == c], minlength=n_obj + 1) > 0] = c
        del lab_w, cls_w
        obj = labels > 0
        boundary = np.zeros(labels.shape, bool)
        boundary[0, :] |= obj[0, :]; boundary[-1, :] |= obj[-1, :]
        boundary[:, 0] |= obj[:, 0]; boundary[:, -1] |= obj[:, -1]
        d = labels[1:, :] != labels[:-1, :]
        boundary[1:, :] |= obj[1:, :] & d; boundary[:-1, :] |= obj[:-1, :] & d
        d = labels[:, 1:] != labels[:, :-1]
        boundary[:, 1:] |= obj[:, 1:] & d; boundary[:, :-1] |= obj[:, :-1] & d
        del d, obj
        perim = np.bincount(labels[boundary], minlength=n_obj + 1).astype(float)
        del boundary
        score = np.where(perim > 0, area_px / np.maximum(perim, 1), np.inf)
        th = np.where(min_class <= 5, comp_th[np.clip(min_class, 1, 5) - 1], 0)
        drop = (min_class >= 2) & (min_class <= 5) & (score < th)
        drop[0] = False
        dropped = drop[labels]
        del labels
        print(f"post compactness: {n_obj} water objects, {int(drop.sum())} removed "
              f"({int(dropped.sum())} px, classes 2-5 only)")
        out[dropped] = 0
        del dropped, drop, score, th, perim, min_class, area_px
    del water
flood &= np.isin(out, FLOOD)  # snow only sees flood the desert / coherence / compactness steps kept


possible = None
if args.snow_possible:
    with rasterio.open(args.snow_possible) as src:
        possible = src.read(1) == 1
    print(f"snow possible px: {possible.sum()}")
    if not possible.any():
        print("snow impossible everywhere: snow step skipped")
        args.snow = None

if args.snow:
    with rasterio.open(args.snow) as src:
        snow = src.read(1)
        age = src.read(2) if src.count >= 2 else None
    if age is None:
        print("WARNING: snow file has no age band (older snow_latest_clear.py): "
              "116 too-early clearance cannot be set; rerun snow_latest_clear.py")
    sea = ocean()
    print(f"ocean px (left alone): {sea.sum()}")
    flood &= ~sea & np.isin(out, FLOOD)  # desert 200 and removed patches are not snow candidates
    water = flood | ((res == PERMANENT) & ~sea)
    if possible is not None:
        water &= possible
    recent = water & (snow >= 1) & (snow <= ICE_RECENT_DAYS)
    cloud = water & (snow == 200) & (out != UNDETERMINED)  # desert 200 wins over 250
    # 106 / 116 on permanent water and flood, only where snow or ice is physically possible
    fl = water if possible is not None else np.zeros_like(flood)
    if possible is None:
        print("no --snow-possible: 106 / 116 not set")
    early_snow = fl & (snow > ICE_RECENT_DAYS) & (snow <= WINDOW)
    early_clear = (fl & (snow == 0) & (age > ICE_RECENT_DAYS) & (age <= WINDOW)
                   if age is not None else np.zeros_like(flood))
    out[recent] = ICE
    out[early_snow] = EARLY_SNOW
    out[early_clear] = EARLY_CLEAR
    out[cloud] = SNOW_CLOUD
    print(f"snow: -> 100: {recent.sum()}, -> 106: {early_snow.sum()}, "
          f"-> 116: {early_clear.sum()}, -> 250: {cloud.sum()}")


profile.update(compress="deflate", tiled=True, blockxsize=256, blockysize=256)
with rasterio.open(args.out, "w", **profile) as dst:
    dst.write(out, 1)
u, c = np.unique(out, return_counts=True)
print("output classes:", dict(zip(u.tolist(), c.tolist())))
print(f"-> {args.out}")

if args.vv:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from Quick_look import quicklook
    png = args.quicklook or re.sub(r"(_result)?\.tif$", "_quicklook.png", args.out)
    try:
        quicklook(args.out, args.vv, png, title=args.quicklook_title)
    except Exception as e:  # a failed PNG must not fail the masking
        print(f"[quicklook] failed: {e}", flush=True)
else:
    print("[quicklook] skipped: no --vv given")
