# Post_masks: desert, coherence, compactness and snow on the RAPID result

`apply_masks.py` turns `rapid/Morph_no_coh.tif` (RAPID classes 0-5) into the result.
`run_scenes.sh` runs it without coherence (real-time result `result/<S1_NAME>_result.tif`);
`run_coherence.sh` runs it again on the same `Morph_no_coh.tif` with coherence
(`result/<S1_NAME>_coh_result.tif`). `desert_candidates.py` selects the desert flood
pixels that need coherence.

## Why

- **Snow.** Water under snow or ice looks like land to SAR, and frozen lakes can look
  like flood. The old RAPID input mask flagged snow if Sentinel-2 saw it on *any* day of
  a 15-day window, so snow that melted before the S1 date removed correctly detected
  flood (e.g. `S1A_IW_GRDH_1SDV_20220501T001528_..._05229E_121A`, Red River). Now only
  the latest clear S2 view counts, and only where snow or ice is physically possible.
- **Desert / beach.** Dry sand is as dark as water in SAR. Flood in the desert mask
  (desert raster ∩ ESA WorldCover class 60) is decided by Sentinel-1 coherence; without
  coherence it is undetermined (200), not removed, because inundated beaches and tidal
  flats are real water (e.g. `S1A_IW_GRDH_1SDV_20251227T200851_..._07D522_C3E7`, Gulf of
  Carpentaria).

## Output classes

| Value | Meaning |
|---|---|
| 0–5 | RAPID classes (0 non-water, 1 permanent water, 2–5 flood) |
| 100 | determined ice: snow on the latest clear S2 view, 1–5 days back (1 = S1 day) |
| 106 | affirmative snow: water pixel, snow possible, latest clear S2 view shows snow but is 6–15 days old |
| 116 | plausible snow: water pixel, snow possible, latest clear S2 view shows no snow but is 6–15 days old |
| 200 | undetermined desert: flood in the desert mask that coherence could not confirm (always without coherence) |
| 250 | water under S2 cloud / cloud shadow for the whole window: snow undecidable |
| 255 | no data |

With `--vv Gamma0_VV.tif` a quicklook is drawn next to the result (`_result.tif` →
`_quicklook.png`, `_coh_result.tif` → `_coh_quicklook.png`): VV dB | VV + water 1-5 |
VV + all classes, by `../Quick_look.py`.

## Rules, in the order applied

**1. Desert** (flood classes 2–5 inside the desert mask; `--desert VRT`):

| Event coherence (pre1, co) | dCoh = baseline (pre2, pre1) − event | Result |
|---|---|---|
| > 0.5 | – | 0 (dry) |
| ≤ 0.5 | ≥ 0.25 | keep flood class |
| ≤ 0.5 | < 0.25, or no coherence | 200 |

Without `--coh` (real-time result) every desert flood pixel is 200.
`run_coherence.sh` fetches coherence only for scenes with desert flood, and only for the
bursts that contain it.

**2. Coherent patches** (only with `--coh`; `--no-coh-patch` turns it off). Before snow,
so a patch it removes never gets a snow label. Pixels of flood classes 2–5 are grouped
into 8-connected patches; desert-undetermined 200, permanent water and non-water split
patches and are never changed. High event coherence means the surface did not change
between pre1 and the event, so the patch is not new water. The rule only deletes and is
strict:

| Condition (all required) | Default option |
|---|---|
| 25th percentile of the patch's event coherence (pre1, co) > 0.75 | `--coh-patch-th 0.75`, `--coh-patch-pct 25` |
| coherence on at least half of the patch's pixels | `--coh-patch-min-cover 0.5` |
| patch at least 0.1 km² (coherence is coarser than the 20 m RAPID grid) | `--coh-patch-min-km2 0.1` |
| → patch set to 0; otherwise unchanged | `--coh-patch-classes 2,3,4,5` |

Patches without enough coherence are kept. The 25th percentile > 0.75 with ≥ 0.1 km²
follows earlier tests (much less deletion of VV-dark, likely real water than median >
0.5); 0.75 fits HyP3 burst coherence (5x1 looks) only.

**3. Whole-object compactness** (always; `--no-post-compactness` turns it off). The RAPID
morph check repeated on what steps 1–2 left, because removed pixels can leave thin
fragments: 8-connected water of classes 1–5 together, judged with the threshold of its
most reliable class (`--post-compactness 0,1.2,1.6,2.0,2.4`, as RAPID morph). Score =
area / 4-connected boundary pixels. Objects containing class 1 are kept; a failing
object loses only its class 2–5 pixels. Where steps 1–2 removed nothing it changes
nothing, since RAPID morph already applied the same check.

**4. Snow** (non-ocean water, classes 1–5 left by steps 1–3, where snow is physically
possible). Only a clear S2 view 1–5 days back is affirmative evidence.

| Latest clear S2 view | Result |
|---|---|
| snow, 1–5 days back | 100 |
| no snow, 1–5 days back | flood label kept |
| snow, 6–15 days back | 106 affirmative snow |
| no snow, 6–15 days back | 116 plausible snow (needs band 2 of `snow_latest_clear.py`) |
| none, cloud only (200) | 250, but a desert 200 stays 200 |

106 and 116 need `--snow-possible`: they go only where GFS / ERA5 + DEM say snow or ice
is possible. Ocean (Natural Earth 10m polygons, rasterized on the RAPID grid) is never
changed.

## Inputs

Made by `../S1_download/` (see its README): `snow_possible.py`
(`post/<S1_NAME>_snow_possible.tif`), `snow_latest_clear.py` (`post/<S1_NAME>_snow.tif`,
only when snow is possible) and `find_bursts.py` / `hyp3_coh.py` / `coh_loss.py`
(`coherence/<S1_NAME>_coh.tif`).

The snow step has a real-time and a research product. Within about a week of the S1
time `snow_possible.py` uses GFS (prints `PRODUCT realtime <date>`); from that date on it
uses ERA5, whose lake model has ice on more lakes (prints `PRODUCT research`). To
upgrade, delete `post/` and `result/` and rerun `run_scenes.sh` (RAPID is not rerun).

```bash
S=S1A_IW_GRDH_1SDV_20251227T200851_20251227T200916_062505_07D522_C3E7
python apply_masks.py $S/rapid/Morph_no_coh.tif $S/result/${S}_result.tif \
    --desert $DESERT_MASK_VRT --desert-out $S/post/${S}_desert.tif \
    --snow-possible $S/post/${S}_snow_possible.tif --snow $S/post/${S}_snow.tif \
    --vv $S/input/Gamma0_VV.tif
# with coherence:
python apply_masks.py $S/rapid/Morph_no_coh.tif $S/result/${S}_coh_result.tif \
    --desert $DESERT_MASK_VRT --coh $S/coherence/${S}_coh.tif \
    --desert-corrected-out $S/coherence/${S}_desert_corrected.tif \
    --snow-possible $S/post/${S}_snow_possible.tif --snow $S/post/${S}_snow.tif \
    --vv $S/input/Gamma0_VV.tif
```

WorldCover is read from `--worldcover-dir` or `RAPID_WORLDCOVER_DIR` when set (as
`AncillaryData.py`), else downloaded. `--desert wc60` uses WorldCover class 60 alone
when the desert raster is unavailable.
