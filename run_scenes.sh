#!/bin/bash
# RAPID real-time chain for named Sentinel-1 GRD scenes, in the order given:
#   input  : CDSE download + SNAP (or the user's own Gamma0 tifs), LIA mask
#   rapid  : RAPID.py -> <S1_NAME>/rapid/Morph_no_coh.tif
#   post   : snow-possible map (GFS / ERA5), S2 latest-clear snow, desert mask, compactness
#            -> <S1_NAME>/result/<S1_NAME>_result.tif + _quicklook.png
# The real-time result leaves flood in the desert mask as 200 (undetermined). The coherence
# step (on by default, COHERENCE=true) then resolves it with Sentinel-1 coherence (HyP3) after
# all scenes -> <S1_NAME>_coh_result.tif. COHERENCE=false skips it (run_coherence.sh can run it later).
#
#   OUTPUT_ROOT=/path/out bash run_scenes.sh <S1_NAME> [<S1_NAME> ...]
#
# Environment:
#   OUTPUT_ROOT        required; one folder per scene: OUTPUT_ROOT/<S1_NAME>/
#   DOWNLOAD_S1=true   true: download from CDSE and process with SNAP (recommended)
#                      false: use the user's tifs in INPUT_ROOT/<S1_NAME>/
#   CDSE_USERNAME / CDSE_PASSWORD   required when DOWNLOAD_S1=true (never put them in a tracked file)
#   INPUT_ROOT         required when DOWNLOAD_S1=false; read only, nothing is written there
#   VV_NAME=Gamma0_VV.tif  VH_NAME=Gamma0_VH.tif  INC_ANGLE_NAME=incidenceAngleFromEllipsoid.tif
#                      file names inside INPUT_ROOT/<S1_NAME>/. When the incidence-angle file
#                      exists, VV / VH are normalized (divided by cos of the ellipsoid incidence
#                      angle) into <S1_NAME>/input/ and the LIA mask is computed; otherwise VV / VH
#                      are taken as already normalized and RAPID runs without the LIA mask.
#   LIA_NAME           optional local incidence angle file (degrees, e.g. from GAMMA) inside
#                      INPUT_ROOT/<S1_NAME>/: the LIA mask is LIA > 50 from it (no DEM or orbit
#                      direction needed). Without it the LIA is computed from the incidence angle
#                      and a DEM; the look direction comes from the S1 product or catalogue, or
#                      from the incidence-angle raster itself (any sensor).
#   ORBIT_DIRECTION    ASCENDING / DESCENDING; Sentinel-1 only, rarely needed (see cal_LIA.py)
#   RAPID_SAMPLE_MASK  auto (default): low-incidence switch on when the smallest ellipsoid incidence
#                      angle (input/incidence_min_deg.txt) is below 20 deg: ocean-connected water
#                      left out of the initial sample, -11 dB median cap (sample_mask.py); old / all
#                      force it off / on
#   DESERT_MASK_VRT    global desert raster (VRT); unset = no desert step (warning)
#   SNOW_MODEL=auto    auto: ERA5 when it covers the S1 hour (about 6 days behind), else GFS
#                      (real time); gfs: always GFS
#   COHERENCE=true     recommended: after all scenes, run run_coherence.sh on the completed ones
#                      (Earthdata account with HyP3 credits, DESERT_MASK_VRT; waits for HyP3)
#                      false: real-time result only
#   S1PRO_ENV=s1pro  RAPID_ENV=RAPID_python   conda environments
#   RAPID_SCRATCH_ROOT=${SLURM_TMPDIR:-/tmp}  RAPID / Dask temporary files
#   SNAP_THREADS, SNAP_HEAP   optional SNAP limits (e.g. 16, 40G)
#
# Every stage is skipped when its outputs exist; delete a stage folder to rerun that stage
# (rapid/ needs input/, post/ and result/ need rapid/). Logs: <S1_NAME>/logs/<stage>.log.
set -u
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
S1=$script_dir/S1_download
output_root=${OUTPUT_ROOT:-}
download_s1=${DOWNLOAD_S1:-true}
input_root=${INPUT_ROOT:-}
vv_name=${VV_NAME:-Gamma0_VV.tif}
vh_name=${VH_NAME:-Gamma0_VH.tif}
inc_name=${INC_ANGLE_NAME:-incidenceAngleFromEllipsoid.tif}
lia_name=${LIA_NAME:-}
orbit_direction=${ORBIT_DIRECTION:-}
desert_vrt=${DESERT_MASK_VRT:-}
snow_model=${SNOW_MODEL:-auto}
coherence=${COHERENCE:-true}
s1pro_env=${S1PRO_ENV:-s1pro}
rapid_env=${RAPID_ENV:-RAPID_python}
scratch_root=${RAPID_SCRATCH_ROOT:-${SLURM_TMPDIR:-/tmp}}

die() { echo "$*" >&2; exit 2; }
[[ -n "$output_root" ]] || die "Set OUTPUT_ROOT."
[[ $# -gt 0 ]] || die "Usage: OUTPUT_ROOT=... $0 <S1_NAME> [<S1_NAME> ...]"
case "${download_s1,,}" in true|1|yes) download_s1=true ;; false|0|no) download_s1=false ;;
    *) die "DOWNLOAD_S1 must be true or false." ;; esac
case "$snow_model" in auto|gfs) ;; *) die "SNOW_MODEL must be auto or gfs." ;; esac
case "${coherence,,}" in true|1|yes) coherence=true ;; false|0|no) coherence=false ;;
    *) die "COHERENCE must be true or false." ;; esac
[[ "$coherence" == false || -n "$desert_vrt" ]] \
    || die "The coherence step (COHERENCE=true, the default) needs DESERT_MASK_VRT; set COHERENCE=false to run without it."
if [[ "$coherence" == true && -z "${EARTHDATA_TOKEN:-}" ]]; then
    grep -qs "urs.earthdata.nasa.gov" "${HYP3_NETRC:-$HOME/.netrc}" \
        || die "The coherence step (COHERENCE=true, the default) needs an Earthdata login: EARTHDATA_TOKEN or a urs.earthdata.nasa.gov entry in ~/.netrc. Set COHERENCE=false to run without it."
fi
output_root=$(realpath -m -- "$output_root")
if [[ "$download_s1" == true ]]; then
    [[ -n "${CDSE_USERNAME:-}" && -n "${CDSE_PASSWORD:-}" ]] || die "Set CDSE_USERNAME and CDSE_PASSWORD."
else
    [[ -n "$input_root" ]] || die "Set INPUT_ROOT when DOWNLOAD_S1=false."
    input_root=$(realpath -e -- "$input_root") || die "INPUT_ROOT does not exist."
    case "$output_root/" in "$input_root/"*) die "OUTPUT_ROOT must not be inside INPUT_ROOT." ;; esac
fi
[[ -z "$desert_vrt" || -f "$desert_vrt" ]] || die "DESERT_MASK_VRT does not exist: $desert_vrt"
[[ -n "$desert_vrt" ]] || echo "WARNING: DESERT_MASK_VRT not set: no desert step" >&2
mkdir -p -- "$output_root"

py_s1() { conda run --no-capture-output -n "$s1pro_env" python -u "$@"; }

stage_input() {  # sets vv, vh, lia
    local s=$1 X=$2 I=$2/input log=$2/logs/download.log
    lia=""
    if [[ "$download_s1" == true ]]; then
        vv=$I/Gamma0_VV.tif; vh=$I/Gamma0_VH.tif; lia=$I/${s}_LIA.tif
        [[ -s $vv && -s $vh && -s $lia ]] && return 0
        mkdir -p "$I"
        echo "[$s] input: CDSE download + SNAP -> $I"
        py_s1 "$S1/Sentinel_1_specific_name_download_process.py" "$s" "$I" --scene-dir >> "$log" 2>&1 \
            || { echo "download/SNAP failed"; return 1; }
        local angle; angle=$(find "$I" -maxdepth 1 -name '*incidenceAngleFromEllipsoid.tif' -print -quit)
        [[ -s $vv && -s $vh && -n "$angle" ]] || { echo "SNAP outputs incomplete"; return 1; }
        py_s1 "$S1/inc_min.py" "$angle" "$I/incidence_min_deg.txt" >> "$log" 2>&1 || echo "[$s] input: incidence minimum not computed"
        py_s1 "$S1/cal_LIA.py" "$s" "$I" --incidence-angle "$angle" --metadata-dir "$I" \
            ${orbit_direction:+--orbit-direction "$orbit_direction"} >> "$log" 2>&1 || { echo "LIA failed"; return 1; }
        # Keep only what a rerun needs (Gamma0_VV/VH, LIA); SNAP intermediates go.
        rm -f -- "$I"/*.zip "$I"/*_DEM.tif "$I"/*incidenceAngleFromEllipsoid.tif "$I"/*localIncidenceAngle.tif \
            "$I"/*_gamma0-rtc.tif "$I"/*_manifest.safe "$I"/*_proc.xml
    else
        local D=$input_root/$s
        local uvv=$D/$vv_name uvh=$D/$vh_name inc=$D/$inc_name ulia=""
        [[ -f $uvv && -f $uvh ]] || { echo "missing $uvv or $uvh"; return 1; }
        if [[ -n $lia_name ]]; then
            ulia=$D/$lia_name
            [[ -f $ulia ]] || { echo "LIA_NAME set but $ulia is missing"; return 1; }
        fi
        if [[ -f $inc ]]; then
            vv=$I/Gamma0_VV.tif; vh=$I/Gamma0_VH.tif
            if [[ ! -s $I/incidence_min_deg.txt ]]; then
                mkdir -p "$I"
                py_s1 "$S1/inc_min.py" "$inc" "$I/incidence_min_deg.txt" >> "$log" 2>&1 || echo "[$s] input: incidence minimum not computed"
            fi
        else
            echo "[$s] input: no $inc_name: VV/VH taken as normalized" | tee -a "$log"
            vv=$uvv; vh=$uvh
        fi
        if [[ -z $ulia && ! -f $inc ]]; then
            echo "[$s] input: no LIA file and no incidence angle: no LIA mask" | tee -a "$log"
            return 0
        fi
        lia=$I/${s}_LIA.tif
        [[ -s $vv && -s $vh && -s $lia ]] && return 0
        mkdir -p "$I"
        if [[ -f $inc ]]; then
            echo "[$s] input: normalizing the user's Gamma0 with $inc_name -> $I"
            py_s1 "$S1/normalize_gamma0.py" "$uvv" "$uvh" "$inc" "$I" >> "$log" 2>&1 || { echo "normalization failed"; return 1; }
        fi
        if [[ -n $ulia ]]; then
            echo "[$s] input: LIA mask from $lia_name"
            py_s1 "$S1/cal_LIA.py" "$s" "$I" --lia-raster "$ulia" >> "$log" 2>&1 || { echo "LIA failed"; return 1; }
        else
            py_s1 "$S1/cal_LIA.py" "$s" "$I" --incidence-angle "$inc" --metadata-dir "$D" \
                ${orbit_direction:+--orbit-direction "$orbit_direction"} >> "$log" 2>&1 || { echo "LIA failed"; return 1; }
            rm -f -- "$I/DEM_merged.tif"
        fi
    fi
}

failed=(); done_ok=()
for s in "$@"; do
    X=$output_root/$s
    mkdir -p "$X/logs"
    echo "[$s] start $(date -u +%FT%TZ)"
    stage_input "$s" "$X" || { echo "[$s] FAILED input (see logs/download.log)" >&2; failed+=("$s:input"); continue; }
    printf 'VV=%s\nVH=%s\nLIA=%s\n' "$vv" "$vh" "$lia" > "$X/logs/inputs.txt"

    # low-incidence switch (sample_mask.py): smallest ellipsoid incidence angle of the scene, if known
    if [[ -s $X/input/incidence_min_deg.txt ]]; then export RAPID_INC_MIN=$(head -1 "$X/input/incidence_min_deg.txt"); else unset RAPID_INC_MIN; fi
    morph=$X/rapid/Morph_no_coh.tif
    if [[ ! -s $morph ]]; then
        echo "[$s] rapid"
        largs=(); [[ -n "$lia" ]] && largs=(--LIA_path "$lia")
        conda run --no-capture-output -n "$rapid_env" python -u "$script_dir/RAPID.py" "$vv" "$vh" "$output_root" \
            --granules "$s" --scratch_dir "$scratch_root" "${largs[@]}" >> "$X/logs/rapid.log" 2>&1
        [[ -s $morph ]] || { echo "[$s] FAILED rapid (see logs/rapid.log)" >&2; failed+=("$s:rapid"); continue; }
    fi

    P=$X/post; Rd=$X/result; result=$Rd/${s}_result.tif; log=$X/logs/post.log
    if [[ ! -s $result ]]; then
        echo "[$s] post"
        mkdir -p "$P" "$Rd"
        sp=$P/${s}_snow_possible.tif
        if [[ ! -s $sp ]]; then
            gfs=(); [[ "$snow_model" == gfs ]] && gfs=(--gfs)
            py_s1 "$S1/snow_possible.py" "$s" "$morph" "$sp" "${gfs[@]}" >> "$log" 2>&1 \
                || { echo "[$s] FAILED snow_possible" >&2; failed+=("$s:snow_possible"); continue; }
        fi
        snow_args=(--snow-possible "$sp")
        if [[ "$(conda run -n "$s1pro_env" python -c "import rasterio,sys; print(int((rasterio.open(sys.argv[1]).read(1)==1).any()))" "$sp")" == 1 ]]; then
            sn=$P/${s}_snow.tif
            if [[ ! -s $sn ]]; then
                py_s1 "$S1/snow_latest_clear.py" "$s" "$morph" "$sn" >> "$log" 2>&1 \
                    || { echo "[$s] FAILED snow_latest_clear" >&2; failed+=("$s:snow"); continue; }
            fi
            snow_args+=(--snow "$sn")
        fi
        desert_args=(); [[ -n "$desert_vrt" ]] && desert_args=(--desert "$desert_vrt" --desert-out "$P/${s}_desert.tif")
        py_s1 "$script_dir/Post_masks/apply_masks.py" "$morph" "$result" "${desert_args[@]}" "${snow_args[@]}" \
            --vv "$vv" --quicklook-title "$s  real-time result (no coherence)" >> "$log" 2>&1
        [[ -s $result ]] || { echo "[$s] FAILED post (see logs/post.log)" >&2; failed+=("$s:post"); continue; }
    fi
    echo "[$s] done -> $result"
    done_ok+=("$s")
done

echo "Completed scenes: ${#done_ok[@]}"; printf '  %s\n' "${done_ok[@]}"
echo "Failed scenes: ${#failed[@]}"
(( ${#failed[@]} )) && printf '  %s\n' "${failed[@]}"
coh_rc=0
if [[ "$coherence" == true ]] && (( ${#done_ok[@]} )); then
    echo "== coherence (run_coherence.sh)"
    OUTPUT_ROOT=$output_root DESERT_MASK_VRT=$desert_vrt bash "$script_dir/run_coherence.sh" "${done_ok[@]}" || coh_rc=1
fi
(( ${#failed[@]} == 0 && coh_rc == 0 ))
