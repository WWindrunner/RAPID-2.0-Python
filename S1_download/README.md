# Sentinel-1 download, preprocessing and post-process inputs

Scripts called by `../run_scenes.sh` and `../run_coherence.sh`. They can also be run
by hand, one scene at a time. Environment: `s1pro.yml` (ESA SNAP with `gpt` must be
installed separately and be on `PATH`):

```bash
conda env create -f s1pro.yml
conda activate s1pro
```

## Input stage (`run_scenes.sh`)

| Script | What it does |
|---|---|
| `Sentinel_1_specific_name_download_process.py` | Finds the GRD product on Copernicus Data Space by name, downloads it and processes it with SNAP (pyroSAR; Copernicus 30 m DEM): `Gamma0_VV.tif`, `Gamma0_VH.tif` (normalized by the ellipsoid incidence angle), incidence angles, DEM. Credentials from `CDSE_USERNAME` / `CDSE_PASSWORD`. |
| `cal_LIA.py` | Binary LIA mask `<S1_NAME>_LIA.tif` (1 where the local incidence angle is above 50 degrees: terrain shadow / layover). Uses the SNAP DEM next to the incidence angle, else downloads Copernicus DEM tiles (Planetary Computer). Orbit direction from the manifest / ZIP, the catalogue, or `--orbit-direction`. |
| `normalize_gamma0.py` | For your own unnormalized Gamma0: `Gamma0 / cos(ellipsoid incidence angle)` into a new folder. |

```bash
python Sentinel_1_specific_name_download_process.py <S1_NAME> <SCENE_DIR> --scene-dir
python cal_LIA.py <S1_NAME> <SCENE_DIR> --incidence-angle <SCENE_DIR>/<...>incidenceAngleFromEllipsoid.tif \
    --metadata-dir <SCENE_DIR> [--orbit-direction ASCENDING]
python normalize_gamma0.py <GAMMA0_VV> <GAMMA0_VH> <ELLIPSOID_INCIDENCE_ANGLE> <OUT_DIR>
```

Only the SNAP chain is supported for downloads; Gamma0 from other chains (e.g. ASF
HyP3 RTC) gave different flood maps in our tests.

## Post stage (`run_scenes.sh`)

| Script | What it does |
|---|---|
| `snow_possible.py` | Where snow or ice is physically possible at the S1 time: 2 m temperature moved to the DEM height, model snow depth, lake / sea ice. ERA5 (Google ARCO copy) when it covers the S1 hour (ERA5T, about 6 days behind), else NOAA GFS (a few hours behind). Tags the output `research` (ERA5) or `realtime` (GFS); `--gfs` forces GFS. Last line: `SNOW_POSSIBLE` / `SNOW_IMPOSSIBLE`. |
| `snow_latest_clear.py` | Only when snow is possible: per pixel, Sentinel-2 SCL of the latest clear view in the 15 days up to the S1 day (Planetary Computer). Band 1: snow and its age (1-15 days), 0 no snow, 200 cloud only, 255 no data; band 2: age of the latest clear view. |

```bash
python snow_possible.py <S1_NAME> <rapid/Morph_no_coh.tif> <post/S1_NAME_snow_possible.tif> [--gfs]
python snow_latest_clear.py <S1_NAME> <rapid/Morph_no_coh.tif> <post/S1_NAME_snow.tif>
```

## Coherence stage (`run_coherence.sh`, optional)

| Script | What it does |
|---|---|
| `find_bursts.py` | ASF catalogue: the SLC bursts of the scene that contain desert flood candidates, and the two earlier acquisitions of each burst (`LOOKBACK_DAYS`, default 40). |
| `hyp3_coh.py` | HyP3 burst InSAR jobs (looks 5x1): event pair (pre1, co) and baseline pair (pre2, pre1) per burst; `submit`, `fetch`, `credits`. `fetch` keeps only the coherence raster (`*_corr.tif`) of each product. Pairs already on disk are never submitted again. Login: `EARTHDATA_TOKEN`, or `urs.earthdata.nasa.gov` in `~/.netrc`. |
| `coh_loss.py` | Mosaics the burst coherence onto the RAPID grid: `<S1_NAME>_coh.tif` (band 1 baseline, band 2 event coherence, band 3 loss = baseline - event) and a PNG of the loss. |

```bash
python find_bursts.py <S1_NAME> bursts.json 40 candidates.tif
python hyp3_coh.py submit bursts.json hyp3 <JOB_NAME>     # then, until pending is 0:
python hyp3_coh.py fetch  bursts.json hyp3 <JOB_NAME>
python coh_loss.py hyp3 <rapid/Morph_no_coh.tif> <coherence/S1_NAME>
```
