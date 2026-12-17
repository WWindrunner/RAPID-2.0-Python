# RAPID
## v2.0

RAPID (RAdar-Produced Inundation Diary) maps surface water and floods from Sentinel-1
SAR images. You give it the names of Sentinel-1 GRD scenes (or your own Gamma0 tifs);
for each scene it writes a classified flood map (GeoTIFF) and a quicklook (PNG).

Each scene first gets a real-time result. The coherence step, which is part of RAPID and
on by default, then refines it with Sentinel-1 coherence (see
[Coherence step](#4-coherence-step-on-by-default)). We recommend keeping it on; it can
be turned off with `COHERENCE=false`.


## 1. What you need

| Item | Needed for | Notes |
|---|---|---|
| Linux, Bash, conda (Miniconda / Miniforge) | everything | Slurm optional (see [Running without Slurm](#running-without-slurm)) |
| ESA SNAP 12 with the Sentinel-1 Toolbox (`gpt` on `PATH`) | download mode | Preprocessing of the downloaded scene |
| Copernicus Data Space (CDSE) account | download mode | Free: https://dataspace.copernicus.eu |
| Global desert mask raster (VRT) | desert step | Available from the RAPID team (contact below); without it the desert step is skipped |
| Internet access | everything | Ancillary data are downloaded on the fly (WorldCover, JRC water occurrence, Copernicus DEM, Sentinel-2, GFS / ERA5) |
| NASA Earthdata account with ASF HyP3 credits | coherence step (on by default) | Free account: https://urs.earthdata.nasa.gov |

Computing resources, from our tests: one scene takes 1.5 to 2 hours with 16 CPU cores
and 120 GB of memory in a Slurm job (up to about 4 hours without Slurm), and about 3 to 5 GB of disk (see [Disk space](#6-disk-space-and-reruns)).


## 2. Installation

```bash
git clone <this repository> RAPID-2.0-Python
cd RAPID-2.0-Python

conda env create -f requirements.yml          # environment "RAPID_python" (RAPID itself)
conda env create -f S1_download/s1pro.yml     # environment "s1pro" (download, preprocessing, post-process)
```

**ESA SNAP** (only for download mode):

1. Download the SNAP 12 installer for Linux from https://step.esa.int/main/download/snap-download/
   and install it with the Sentinel-1 Toolbox.
2. Put SNAP's `bin` folder on your `PATH`, e.g. in `~/.bashrc`:
   `export PATH=/path/to/esa-snap/bin:$PATH`
3. Check: `gpt -h` prints the SNAP Graph Processing Tool help.

**Accounts**: export the CDSE login in the shell (never write it into a file that is
tracked by git):

```bash
export CDSE_USERNAME=your_cdse_user
export CDSE_PASSWORD=your_cdse_password
```

For the coherence step (on by default), add your Earthdata login to `~/.netrc` (or export
an Earthdata token as `EARTHDATA_TOKEN`):

```text
machine urs.earthdata.nasa.gov login <earthdata_user> password <earthdata_password>
```

(`chmod 600 ~/.netrc`.)

**Optional local copies** of ancillary data, to avoid repeated downloads:

| Variable | Content |
|---|---|
| `RAPID_GSW_DIR` | JRC Global Surface Water occurrence tiles `occurrence_<lon>_<lat>v1_4_2021.tif` |
| `RAPID_WORLDCOVER_DIR` | ESA WorldCover tiles `ESA_WorldCover_10m_*_<tile>_Map.tif` |
| `RAPID_OCEAN_SHP` | Ocean polygon shapefile (default: Natural Earth 10 m, downloaded) |


## 3. Running RAPID

### Quick start (recommended: give the scene name)

```bash
export CDSE_USERNAME=...  CDSE_PASSWORD=...
OUTPUT_ROOT=/path/to/results \
DESERT_MASK_VRT=/path/to/global_desert_mask.vrt \
bash run_scenes.sh S1A_IW_GRDH_1SDV_20220501T001528_20220501T001603_043010_05229E_121A
```

This needs the Earthdata login above, because the coherence step is on by default; add
`COHERENCE=false` to get the real-time result only.

Several scene names can be given; they are processed one after another, and a failed
scene is reported without stopping the others. Each scene gets its own folder
`OUTPUT_ROOT/<S1_NAME>/`, and the final map is `result/<S1_NAME>_result.tif`.

For each scene, `run_scenes.sh` runs these stages:

| Stage | What happens | Folder |
|---|---|---|
| input | Download from CDSE and preprocessing with SNAP (or your own tifs), terrain-shadow mask | `input/` |
| rapid | Water and flood classification | `rapid/` |
| post | Snow / ice, desert and shape checks on the RAPID map; quicklook | `post/`, `result/` |
| coherence (on by default, after all scenes) | Coherence-based refinement, see below | `coherence/`, `result/` |

### Using your own SAR tifs

We recommend giving the Sentinel-1 product name and letting RAPID download and
preprocess the scene with its SNAP chain: we have seen different flood maps from
Gamma0 produced by different preprocessing chains, and RAPID was tuned on this chain.
Your own Gamma0 tifs are accepted as well:

```bash
DOWNLOAD_S1=false INPUT_ROOT=/path/to/my_scenes \
OUTPUT_ROOT=/path/to/results DESERT_MASK_VRT=/path/to/global_desert_mask.vrt \
bash run_scenes.sh S1A_IW_GRDH_1SDV_..._121A
```

with the files in one folder per scene, named by the S1 product name:

```text
/path/to/my_scenes/S1A_IW_GRDH_1SDV_..._121A/
├── Gamma0_VV.tif                       linear Gamma0 power (not dB, not amplitude)
├── Gamma0_VH.tif
└── incidenceAngleFromEllipsoid.tif     optional: ellipsoid incidence angle (degrees)
```

- The S1 product name is still required: the snow step needs the acquisition time,
  and the coherence step finds the scene by name.
- Other file names: set `VV_NAME`, `VH_NAME`, `INC_ANGLE_NAME`.
- RAPID never writes into `INPUT_ROOT`; `OUTPUT_ROOT` must not be inside it.

**Normalization.** RAPID expects Gamma0 normalized by the ellipsoid incidence angle
(`Gamma0 / cos(incidence angle)`). The SNAP chain always does this. For your own tifs:

- With `incidenceAngleFromEllipsoid.tif`: VV and VH are normalized into
  `<S1_NAME>/input/`, and the terrain-shadow (LIA) mask is computed (a Copernicus DEM is
  downloaded for it).
- Without it: VV and VH are assumed to be normalized already and are used as they are;
  RAPID runs without the terrain-shadow mask, unless you give a LIA file (below).

**Terrain-shadow (LIA) mask.** If your processor already gives the local incidence angle
(e.g. GAMMA), set `LIA_NAME` to that file (in degrees): the mask is LIA > 50 taken from it,
with no DEM download and no orbit information. Otherwise the LIA is computed from the
incidence angle and a DEM. That needs the direction towards the sensor: for Sentinel-1 it
is read from the product or the Copernicus catalogue, and if neither is available it is
taken from the incidence-angle raster itself (the angle grows away from the sensor), which
also works for other sensors such as RCM or RADARSAT-2.

Normalization is proven correct in theory and in practice, so provide the incidence
angle when you have it. RAPID still runs and gives usable results without
normalization in most cases.

**Low incidence angles (e.g. RADARSAT-2, RCM).** At low incidence angles calm water
can be brighter than land and wind-roughened sea water near the coast spoils the
initial water sample. When the scene's smallest ellipsoid incidence angle is below
20 deg, RAPID therefore (1) leaves the ocean and the water connected to it within
10 km of the ocean (JRC occurrence > 0 or WorldCover permanent water) out of the
initial water sample, and (2) drops sample windows whose water median is brighter
than -11 dB. Sentinel-1 IW (about 29-46 deg) never switches this on, so its results
are unchanged. The angle comes from the incidence-angle raster (SNAP chain or
`INC_ANGLE_NAME`); without it the switch stays off. `RAPID_SAMPLE_MASK=old|all`
forces it off or on.

### Running without Slurm

Slurm is not needed. On any Linux machine or server, run `bash run_scenes.sh` as in the
Quick start (use `nohup` or `screen` for long runs). Without a Slurm allocation, RAPID
runs its block processing one block at a time, and temporary files go to `/tmp` (set
`RAPID_SCRATCH_ROOT` to use another disk). We tested this on two scenes: the
results were identical to the Slurm runs, pixel for pixel, and a scene took 1.5 to 4
hours instead of 1.5 hours.

### Running on a Slurm cluster

`submit_script.sh` is a ready-to-edit `sbatch` script: set the two site paths
(repository, conda), `OUTPUT_ROOT`, `DESERT_MASK_VRT` and the scene list, export the CDSE
login in your shell, then `sbatch submit_script.sh`. Inside a Slurm job, RAPID spreads
its block processing over the allocated CPU cores.

### Options

All options are environment variables, set before `bash run_scenes.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `OUTPUT_ROOT` | required | Results, one folder per scene |
| `DESERT_MASK_VRT` | none | Global desert raster; unset = desert step skipped (a warning is printed) |
| `DOWNLOAD_S1` | `true` | `true`: download from CDSE + SNAP; `false`: your own tifs in `INPUT_ROOT` |
| `CDSE_USERNAME`, `CDSE_PASSWORD` | none | CDSE login, required when `DOWNLOAD_S1=true` |
| `INPUT_ROOT` | none | Folder with your tifs, required when `DOWNLOAD_S1=false` |
| `VV_NAME`, `VH_NAME`, `INC_ANGLE_NAME` | `Gamma0_VV.tif`, `Gamma0_VH.tif`, `incidenceAngleFromEllipsoid.tif` | File names inside `INPUT_ROOT/<S1_NAME>/` |
| `LIA_NAME` | none | Local incidence angle file (degrees) inside `INPUT_ROOT/<S1_NAME>/`, e.g. from GAMMA; the LIA mask is taken from it |
| `ORBIT_DIRECTION` | automatic | Sentinel-1 only, rarely needed: `ASCENDING` / `DESCENDING` when the orbit cannot be read from the product or catalogue; without it the look direction is taken from the incidence-angle raster |
| `COHERENCE` | `true` | `true` (recommended): run the coherence step after all scenes (Earthdata account with HyP3 credits and `DESERT_MASK_VRT` needed); `false`: real-time result only |
| `RAPID_SAMPLE_MASK` | `auto` | Low-incidence switch: `auto` = on when the smallest incidence angle is below 20 deg; `old` = always off; `all` = always on |
| `SNOW_MODEL` | `auto` | Weather model for the snow step: `auto` (ERA5 when available, else GFS) or `gfs` |
| `S1PRO_ENV`, `RAPID_ENV` | `s1pro`, `RAPID_python` | Names of the two conda environments |
| `RAPID_SCRATCH_ROOT` | `$SLURM_TMPDIR` or `/tmp` | Temporary files |
| `SNAP_THREADS`, `SNAP_HEAP` | SNAP defaults | Limit SNAP's threads and Java memory, e.g. `16` and `40G` |

Coherence step only (`COHERENCE=true` or `run_coherence.sh`):

| Variable | Default | Meaning |
|---|---|---|
| `LOOKBACK_DAYS` | `40` | How far back to look for the two earlier Sentinel-1 acquisitions |
| `POLL_MINUTES` | `15` | How often to check whether the HyP3 jobs are done |
| `MAX_WAIT_HOURS` | `24` | Give up waiting after this; the scene is then finished without the missing coherence |

### Snow step: real-time and research versions

Whether snow or ice is physically possible is decided from a weather model. NOAA GFS
is available within hours (real time); ECMWF ERA5 is about 6 days behind but describes
lake ice better. With `SNOW_MODEL=auto`, RAPID uses ERA5 when it already covers the
scene time and GFS otherwise; the log says `PRODUCT realtime` (GFS) or
`PRODUCT research` (ERA5). In our tests the two differ mainly on frozen lakes, which GFS
can label as open water; flood pixels change little. To upgrade a real-time result once
ERA5 is available, delete the scene's `post/` and `result/` folders and run
`run_scenes.sh` again (only the post stage is rerun, which takes minutes).


## 4. Coherence step (on by default)

Dry sand can look like water in SAR images. Without coherence, flood pixels inside the
desert mask are therefore not removed but marked **200 (undetermined)**. The
coherence step uses Sentinel-1 interferometric coherence (how much the ground surface
changed between acquisitions) to decide them: dry (0), flood (kept), or still 200. It
also removes flood patches whose surface clearly did not change.

The coherence step is part of RAPID, and we recommend it: without it, desert-region flood
stays undetermined. It needs an Earthdata account with ASF HyP3 credits and the desert
mask, and it waits for HyP3 to process the jobs (usually 1 to 3 hours). `run_scenes.sh`
checks the Earthdata login and `DESERT_MASK_VRT` before it starts. It only does work for scenes
that have flood inside the desert mask; for those, it submits one HyP3 job per Sentinel-1
burst and image pair (8 to 78 jobs per scene in our tests, median 52). Jobs whose
products are already on disk are never submitted again.

It runs after all scenes of a `run_scenes.sh` call. To skip it (real-time result only,
no Earthdata account needed):

```bash
COHERENCE=false OUTPUT_ROOT=/path/to/results DESERT_MASK_VRT=/path/to/global_desert_mask.vrt \
bash run_scenes.sh S1_NAME_1 S1_NAME_2
```

Scenes run with `COHERENCE=false` can get the coherence step later (same `OUTPUT_ROOT`
and `DESERT_MASK_VRT`):

```bash
OUTPUT_ROOT=/path/to/results DESERT_MASK_VRT=/path/to/global_desert_mask.vrt \
bash run_coherence.sh S1_NAME_1 S1_NAME_2
```

The real-time result is kept; the coherence result is written next to it as
`result/<S1_NAME>_coh_result.tif`.


## 5. Output

```text
OUTPUT_ROOT/<S1_NAME>/
├── input/        Gamma0_VV.tif, Gamma0_VH.tif (normalized), <S1_NAME>_LIA.tif,
│                 incidence_min_deg.txt (only when downloaded or normalized by RAPID)
├── rapid/        Morph_no_coh.tif (RAPID map before the post-process), WorldCover,
│                 water-occurrence and terrain-shadow masks, TempPol_VV/, TempPol_VH/
├── post/         snow-possible map, Sentinel-2 snow map, desert mask of the scene
├── coherence/    only with the coherence step: coherence rasters and HyP3 products
├── result/       <S1_NAME>_result.tif, <S1_NAME>_quicklook.png
│                 <S1_NAME>_coh_result.tif, <S1_NAME>_coh_quicklook.png (coherence step)
└── logs/         download.log, rapid.log, post.log, coherence.log, inputs.txt
```

Classes of `<S1_NAME>_result.tif` and `<S1_NAME>_coh_result.tif`:

| Value | Meaning |
|---|---|
| 0 | not water |
| 1 | permanent water |
| 2-5 | flood, from most (2) to least (5) reliable |
| 100 | snow / ice: Sentinel-2 saw snow 1-5 days before the SAR image |
| 106 | likely snow: snow possible, Sentinel-2 saw snow, but 6-15 days before |
| 116 | possible snow: snow possible, Sentinel-2 saw no snow, but 6-15 days before |
| 200 | undetermined: flood inside the desert mask, not confirmed by coherence (always 200 without the coherence step) |
| 250 | water where snow could not be checked: Sentinel-2 was cloudy on every day |
| 255 | no data |

If fewer than 5 windows with a usable water sample are found, RAPID does not classify
the scene: `Morph_no_coh.tif` is then the permanent water of the land cover (WorldCover
class 80 = 1, else 0), the log says `[RAPID PW RESULT]`, and the post-process runs as usual.

The quicklook has three panels: SAR image (VV, dB) | water (classes 1-5) on the image |
all classes on the image. More on the post-process rules:
[`Post_masks/README.md`](Post_masks/README.md).


## 6. Disk space and reruns

Each stage is skipped when its outputs already exist, so an interrupted run can simply
be started again with the same command. To redo a stage, delete its folder and rerun:
`rapid/` (needs `input/`), `post/` and `result/` (need `rapid/`), `coherence/`.

Everything a rerun can use is kept by default. If you do not need reruns, these can be
deleted:

| Folder / file | Size per scene | Used for |
|---|---|---|
| `input/Gamma0_VV.tif`, `Gamma0_VH.tif` | 1-2 GB each | rerunning RAPID; quicklooks of the coherence step |
| `rapid/TempPol_VV/`, `TempPol_VH/` | 0.1-1.5 GB each | a fast rerun of the last RAPID step |
| `coherence/hyp3/` | 0.1-1.3 GB (only the coherence rasters are kept) | rerunning the coherence step without new HyP3 jobs (credits) |
| `coherence/<S1_NAME>_coh.tif` | up to 2 GB | rerunning the coherence result quickly |

When a stage fails, the scene is listed under `Failed scenes` with the stage name; the
reason is in `OUTPUT_ROOT/<S1_NAME>/logs/<stage>.log`. A short network outage while
ancillary data are downloaded (e.g. `Could not resolve host`) is a common cause: run the
same command again, and only the failed stage is redone.


## 7. Running RAPID.py alone (advanced)

`run_scenes.sh` is the supported way to run RAPID. The classification alone can be run
on prepared inputs:

```bash
conda activate RAPID_python
python -u RAPID.py <Gamma0_VV.tif> <Gamma0_VH.tif> <OUTPUT_ROOT> --granules <S1_NAME> \
    [--LIA_path <S1_NAME>_LIA.tif] [--inc_angle_path <ellipsoid_incidence_angle.tif>] [--scratch_dir DIR]
```

- The inputs are linear Gamma0 power: co-polarization (VV or HH) first, then
  cross-polarization (VH or HV).
- `--inc_angle_path` makes RAPID normalize the inputs itself; leave it out for inputs
  that are already normalized.
- `--LIA_path` is the binary terrain-shadow mask written by the input stage (1 = excluded).
- Output: `OUTPUT_ROOT/<S1_NAME>/rapid/Morph_no_coh.tif` (classes 0-5, no post-process).
  The post-process is `Post_masks/apply_masks.py` (see its README).
- `RAPID.py config.json` reads the same options from a JSON file.


## Reference
1. Xinyi Shen, et al. (2019), Near-real-time non-obstructed flood inundation mapping using synthetic aperture radar. Remote Sens. Environ., 221, 302–315, https://doi.org/10.1016/j.rse.2018.11.008.
2. Qing Yang, et al. (2021), A high-resolution flood inundation archive (2016–the present) from sentinel-1 SAR imagery over CONUS. Bull. Amer. Meteor. Soc., 102, E1064–E1079, https://doi.org/10.1175/BAMS-D-19-0319.1.

## Contact
Maopu Xu `maopuxu@uwm.edu`
