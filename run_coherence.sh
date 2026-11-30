#!/bin/bash
# Coherence step, run by run_scenes.sh after all scenes (COHERENCE=true, the default), or on its own. Resolves the desert-mask flood that
# the real-time result left as 200 with Sentinel-1 coherence (HyP3 burst InSAR, Earthdata
# account with HyP3 credits needed), then removes highly coherent flood patches.
#   coherence/: candidates.tif, bursts.json, hyp3/{event,baseline}/, <S1_NAME>_coh.tif,
#               <S1_NAME>_desert_corrected.tif
#   result/   : <S1_NAME>_coh_result.tif + <S1_NAME>_coh_quicklook.png
#               (<S1_NAME>_result.tif is not changed)
#
#   OUTPUT_ROOT=/path/out DESERT_MASK_VRT=/path/desert.vrt bash run_coherence.sh <S1_NAME> [...]
#
# Environment:
#   OUTPUT_ROOT, DESERT_MASK_VRT   as for run_scenes.sh (required)
#   Earthdata login: EARTHDATA_TOKEN, or the urs.earthdata.nasa.gov entry of ~/.netrc
#                    (or of the file named by HYP3_NETRC)
#   LOOKBACK_DAYS=40   how far back find_bursts looks for the two earlier acquisitions
#   POLL_MINUTES=15  MAX_WAIT_HOURS=24   HyP3 wait (jobs usually take 1-3 h)
#   S1PRO_ENV=s1pro
# All scenes are submitted first, then each is finished when its jobs are done. A scene can be
# run again: products already on disk are never submitted again (no credits spent).
set -u
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
S1=$script_dir/S1_download
output_root=${OUTPUT_ROOT:-}
desert_vrt=${DESERT_MASK_VRT:-}
lookback=${LOOKBACK_DAYS:-40}
poll_min=${POLL_MINUTES:-15}
max_wait=${MAX_WAIT_HOURS:-24}
s1pro_env=${S1PRO_ENV:-s1pro}
die() { echo "$*" >&2; exit 2; }
[[ -n "$output_root" && $# -gt 0 ]] || die "Usage: OUTPUT_ROOT=... DESERT_MASK_VRT=... $0 <S1_NAME> [...]"
[[ -f "$desert_vrt" ]] || die "Set DESERT_MASK_VRT (the same desert raster run_scenes.sh used)."
output_root=$(realpath -e -- "$output_root") || die "OUTPUT_ROOT does not exist."
py_s1() { conda run --no-capture-output -n "$s1pro_env" python -u "$@"; }

failed=(); waiting=(); done_ok=()

finish() {  # write coh_result from what coherence/ holds (no coherence: desert flood stays 200)
    local s=$1 X=$output_root/$1 C=$output_root/$1/coherence log=$output_root/$1/logs/coherence.log
    local morph=$X/rapid/Morph_no_coh.tif P=$X/post vv coh_args=() snow_args=()
    vv=$(sed -n 's/^VV=//p' "$X/logs/inputs.txt")
    if compgen -G "$C/hyp3/event/*/*_corr.tif" > /dev/null && compgen -G "$C/hyp3/baseline/*/*_corr.tif" > /dev/null; then
        [[ -s $C/${s}_coh.tif ]] || py_s1 "$S1/coh_loss.py" "$C/hyp3" "$morph" "$C/$s" >> "$log" 2>&1 || return 1
        coh_args=(--coh "$C/${s}_coh.tif" --desert-corrected-out "$C/${s}_desert_corrected.tif")
    else
        echo "[$s] no coherence products: desert flood stays 200" | tee -a "$log"
    fi
    snow_args=(--snow-possible "$P/${s}_snow_possible.tif"); [[ -s $P/${s}_snow.tif ]] && snow_args+=(--snow "$P/${s}_snow.tif")
    py_s1 "$script_dir/Post_masks/apply_masks.py" "$morph" "$X/result/${s}_coh_result.tif" --desert "$desert_vrt" \
        "${coh_args[@]}" "${snow_args[@]}" --vv "$vv" --quicklook-title "$s  result with coherence" >> "$log" 2>&1
    [[ -s $X/result/${s}_coh_result.tif ]]
}

# ---- 1: candidates, bursts, submit ----
for s in "$@"; do
    X=$output_root/$s; C=$X/coherence; log=$X/logs/coherence.log
    morph=$X/rapid/Morph_no_coh.tif; desert=$X/post/${s}_desert.tif
    [[ -s $X/result/${s}_result.tif && -s $desert ]] \
        || { echo "[$s] run run_scenes.sh (with DESERT_MASK_VRT) first" >&2; failed+=("$s:not-ready"); continue; }
    if [[ -s $X/result/${s}_coh_result.tif ]]; then echo "[$s] coh_result exists"; done_ok+=("$s"); continue; fi
    mkdir -p "$C"
    n=$(py_s1 "$script_dir/Post_masks/desert_candidates.py" "$morph" "$desert" "$C/candidates.tif" | awk '/^CANDIDATES/ {print $2}')
    echo "[$s] desert flood pixels: ${n:-?}" | tee -a "$log"
    if [[ "${n:-0}" == 0 ]]; then finish "$s" && done_ok+=("$s") || failed+=("$s:finish"); continue; fi
    if [[ ! -s $C/bursts.json ]]; then
        py_s1 "$S1/find_bursts.py" "$s" "$C/bursts.json" "$lookback" "$C/candidates.tif" >> "$log" 2>&1 \
            || { echo "[$s] find_bursts failed (e.g. scene not in the ASF catalog)" | tee -a "$log"; rm -f "$C/bursts.json"; }
    fi
    if [[ ! -s $C/bursts.json ]]; then finish "$s" && done_ok+=("$s") || failed+=("$s:finish"); continue; fi
    py_s1 "$S1/hyp3_coh.py" submit "$C/bursts.json" "$C/hyp3" "$s" >> "$log" 2>&1 \
        || { echo "[$s] HyP3 submit failed (login / credits?), see logs/coherence.log" >&2; failed+=("$s:submit"); continue; }
    tail -1 "$log"
    waiting+=("$s")
done

# ---- 2: wait for HyP3, then finish ----
deadline=$(( $(date +%s) + max_wait * 3600 ))
while (( ${#waiting[@]} )); do
    still=()
    for s in "${waiting[@]}"; do
        X=$output_root/$s; C=$X/coherence; log=$X/logs/coherence.log
        line=$(py_s1 "$S1/hyp3_coh.py" fetch "$C/bursts.json" "$C/hyp3" "$s" 2>> "$log" | tee -a "$log" | tail -1)
        pending=$(awk '/^ready:/ {print $4}' <<< "$line")
        echo "[$s] HyP3 $line"
        if [[ "${pending:-1}" != 0 && $(date +%s) -lt $deadline ]]; then still+=("$s"); continue; fi
        finish "$s" && done_ok+=("$s") || failed+=("$s:finish")
    done
    waiting=("${still[@]}")
    (( ${#waiting[@]} )) && sleep $(( poll_min * 60 ))
done

echo "Completed scenes: ${#done_ok[@]}"; printf '  %s\n' "${done_ok[@]}"
echo "Failed scenes: ${#failed[@]}"
if (( ${#failed[@]} )); then printf '  %s\n' "${failed[@]}"; exit 1; fi
