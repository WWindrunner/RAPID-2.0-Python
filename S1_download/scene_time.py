"""Acquisition time (UTC) from a SAR product name.

  Sentinel-1:  S1A_IW_GRDH_1SDV_20220501T001528_20220501T001603_...  (first time = start)
  RADARSAT-2:  RS2_OK76385_PK678063_DK606752_FQ2_20080415_143807_HH_HV_SLC
  RCM:         RCM1_OK1234567_PK1234567_1_3M28_20210723_105019_HH_HV_GRD
"""
import re
from datetime import datetime

_PATTERNS = (
    (re.compile(r"_(\d{8}T\d{6})_"), "%Y%m%dT%H%M%S"),              # Sentinel-1
    (re.compile(r"_(\d{8}_\d{6})(?=_|\.|$)"), "%Y%m%d_%H%M%S"),     # RADARSAT-2, RCM
)


def scene_time(name):
    for pattern, fmt in _PATTERNS:
        m = pattern.search(name)
        if m:
            return datetime.strptime(m.group(1), fmt)
    raise ValueError(
        f"cannot read the acquisition time from {name!r}: expected a Sentinel-1, RADARSAT-2 "
        "or RCM product name (..._YYYYMMDDTHHMMSS_... or ..._YYYYMMDD_HHMMSS_...)")
