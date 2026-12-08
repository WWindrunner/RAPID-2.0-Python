"""Submit / fetch HyP3 burst InSAR jobs for event and baseline coherence.

  python hyp3_coh.py submit <bursts.json> <product_dir> <job_name>  # pairs not on disk / not submitted
  python hyp3_coh.py fetch  <bursts.json> <product_dir> <job_name>  # download + unzip finished ones
  python hyp3_coh.py credits

Per burst: event pair (pre1, co) and baseline pair (pre2, pre1), looks 5x1, one HyP3
credit-cost job each. Products go to <product_dir>/{event,baseline}/<product>/; only the
coherence raster <product>_corr.tif is extracted from each zip (the rest is not used).
A pair whose product is already on disk is never submitted again, so a rerun costs nothing.

Login: an Earthdata Login token from EARTHDATA_TOKEN, else one requested with the
urs.earthdata.nasa.gov entry of ~/.netrc (or the file named by HYP3_NETRC).
"""
import json
import netrc
import os
import sys
import zipfile
from pathlib import Path

import hyp3_sdk
import requests

LOOKS = "5x1"


def connect():
    token = os.environ.get("EARTHDATA_TOKEN")
    if not token:
        path = os.environ.get("HYP3_NETRC") or os.path.expanduser("~/.netrc")
        auth = netrc.netrc(path).authenticators("urs.earthdata.nasa.gov")
        if not auth:
            raise SystemExit(f"no urs.earthdata.nasa.gov entry in {path}; set EARTHDATA_TOKEN instead")
        r = requests.post("https://urs.earthdata.nasa.gov/api/users/find_or_create_token",
                          auth=(auth[0], auth[2]), timeout=60)
        r.raise_for_status()
        token = r.json()["access_token"]
    return hyp3_sdk.HyP3(token=token)


def wanted_pairs(bursts):
    for b in bursts:
        if b.get("pre1"):
            yield "event", b["pre1"], b["co"]
        if b.get("pre2"):
            yield "baseline", b["pre2"], b["pre1"]


def product_prefix(ref, sec):
    """S1_297169_IW1_20231227T..-BURST, S1_297169_IW1_20240108T..-BURST
    -> S1_297169_IW1_20231227_20240108_ (start of the HyP3 product name)."""
    r, s = ref.split("_"), sec.split("_")
    return f"S1_{r[1]}_{r[2]}_{r[3][:8]}_{s[3][:8]}_"


def on_disk(products, kind, ref, sec):
    d = Path(products) / kind
    return d.is_dir() and any(p.name.startswith(product_prefix(ref, sec)) and any(p.glob("*_corr.tif"))
                              for p in d.iterdir())


def submit(bursts, products, name):
    if not bursts:
        print("submitted 0 jobs; no bursts contain candidate pixels")
        return
    todo = [(k, r, s) for k, r, s in wanted_pairs(bursts) if not on_disk(products, k, r, s)]
    if not todo:
        print("submitted 0 jobs; all pairs on disk")
        return
    hyp3 = connect()
    done = {tuple(j.job_parameters["granules"]) for j in hyp3.find_jobs(name=name)
            if not j.expired()}
    new = [(k, r, s) for k, r, s in todo if (r, s) not in done]
    if new:
        credits = hyp3.check_credits()
        print(f"{len(new)} jobs to submit; credits available: {credits}")
    for kind, ref, sec in new:
        hyp3.submit_insar_isce_burst_job(ref, sec, name=name, looks=LOOKS)
    print(f"submitted {len(new)} jobs; {len(todo) - len(new)} already submitted; "
          f"{sum(1 for _ in wanted_pairs(bursts)) - len(todo)} on disk")


def fetch(bursts, products, name):
    kind_of = {(r, s): k for k, r, s in wanted_pairs(bursts)}
    todo = {(r, s) for k, r, s in wanted_pairs(bursts) if not on_disk(products, k, r, s)}
    ready = len(kind_of) - len(todo)
    pending = failed = 0
    if todo:
        hyp3 = connect()
        seen = set()
        for job in hyp3.find_jobs(name=name):
            pair = tuple(job.job_parameters["granules"])
            if pair not in todo or pair in seen or job.expired():  # expired: no longer downloadable
                continue
            if not job.complete():
                pending += 1
                seen.add(pair)
                continue
            if not job.succeeded():
                print("FAILED:", pair, job.status_code)
                continue
            seen.add(pair)
            out = Path(products) / kind_of[pair]
            out.mkdir(parents=True, exist_ok=True)
            for z in job.download_files(out):
                with zipfile.ZipFile(z) as zf:  # keep only the coherence (*_corr.tif), ~1/10 of the product
                    zf.extractall(out, [m for m in zf.namelist() if m.endswith("_corr.tif")])
                z.unlink()
            ready += 1
        failed = len(todo) - len(seen)  # failed, expired or never submitted
    print(f"ready: {ready}  pending: {pending}  failed: {failed}")


if __name__ == "__main__":
    if sys.argv[1] == "credits":
        print(connect().check_credits())
        sys.exit()
    action, bursts_json, products, name = sys.argv[1:5]
    bursts = json.load(open(bursts_json))
    {"submit": submit, "fetch": fetch}[action](bursts, products, name)
