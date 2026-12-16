import math
import os
import dask
import dask.array as da
from dask import delayed
import numpy as np
from utils import *
from scipy.stats.distributions import chi2
from scipy.special import gamma, iv
import rasterio
import csv
import sys
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal
from sklearn.cluster import KMeans
import scipy.ndimage.filters as filters
from scipy.ndimage import median_filter
from rasterio.windows import Window
from Dist_th import dist_th_window_worker, dist_th_postprocess
from Statistics import KLD_chi2_frm_sample, validate_gmm, get_block, build_Iu_and_meanTransact


def _first_col(x):
    x = np.asarray(x)
    return x[:, 0] if x.ndim == 2 else x


def _mode_0_100_int(values: np.ndarray) -> float:
    v = np.asarray(values).ravel()
    if v.size == 0:
        return float("nan")
    v = np.clip(v.astype(np.int32, copy=False), 0, 100)
    return float(np.argmax(np.bincount(v, minlength=101)))


def _hist_peak(sample: np.ndarray, bin_width: float) -> float:
    s = np.asarray(sample, dtype=np.float64).ravel()
    if s.size == 0:
        return float("nan")
    mn = np.nanmin(s)
    mx = np.nanmax(s)
    if not np.isfinite(mn) or not np.isfinite(mx):
        return float("nan")
    if mx == mn:
        return float(mn)

    start = np.floor(mn / bin_width) * bin_width
    stop = np.ceil(mx / bin_width) * bin_width
    edges = np.arange(start, stop + bin_width * 1.0000001, bin_width, dtype=np.float64)
    if edges.size < 2:
        edges = np.array([start, start + bin_width], dtype=np.float64)

    counts, edges = np.histogram(s, bins=edges)
    pdf = counts.astype(np.float64) / (s.size * bin_width)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return float(centers[int(np.argmax(pdf))])


def build_sample_exclusion(args, ds):
    """
    Exclude from water sampling the ocean and every water body connected to it:
    water = JRC occurrence > 0 (valid 1..100) or WorldCover permanent water (80);
    connected components (8-neighbour) of water | ocean that contain any ocean pixel
    are excluded. Sets ds.water_occurrence_sample (excluded -> 255, i.e. nodata) and
    ds.sample_exclusion (bool). Used only by the three sampling steps.
    """
    from scipy import ndimage
    from Load_Data import save_ancillary_tif
    wo = np.asarray(ds.water_occurrence.compute() if hasattr(ds.water_occurrence, "compute") else ds.water_occurrence)
    lcc = np.asarray(ds.land_cover.compute() if hasattr(ds.land_cover, "compute") else ds.land_cover)
    if getattr(ds, "ocean_mask", None) is None:
        ocean = np.zeros(wo.shape, bool)
    else:
        om = ds.ocean_mask.compute() if hasattr(ds.ocean_mask, "compute") else ds.ocean_mask
        ocean = np.asarray(om) == 1
    water = ((wo > 0) & (wo <= 100)) | (lcc == int(getattr(args, "codePW", 80)))
    lab, n = ndimage.label(water | ocean, structure=np.ones((3, 3), bool))
    touch = np.unique(lab[ocean & (lab > 0)])
    excl = np.isin(lab, touch[touch > 0]) | ocean
    print(f"[sample_exclusion] ocean px {int(ocean.sum())}, water px {int(water.sum())}, "
          f"water px connected to ocean {int((water & excl & ~ocean).sum())}, "
          f"water px kept for sampling {int((water & ~excl).sum())}", flush=True)
    wo_s = np.where(excl, 255, wo).astype(wo.dtype)
    chunks = ds.water_occurrence.chunks if hasattr(ds.water_occurrence, "chunks") else "auto"
    ds.water_occurrence_sample = da.from_array(wo_s, chunks=chunks)
    ds.sample_exclusion = excl
    try:
        save_ancillary_tif(excl, args, out_name=os.path.join("masks", f"{args.granules}_sample_exclusion.tif"),
                           dtype="uint8", nodata=255)
    except Exception as e:
        print(f"[sample_exclusion] could not save tif: {e}", flush=True)
    return args, ds


def select_water_tiles(args, ds):
    """
    Dask-friendly version:
      - Reads tiles from ds.* (dask arrays) by slicing then .compute() to numpy
      - Runs the same MATLAB logic (percentile/while/hist)
      - Stores outputs on ds: r0Sel,c0Sel,nRowsSel,nColsSel,rWaterSeeds,cWaterSeeds,thOcc,modeOcc,medianWater,stdWater,peakWater

    Required in ds:
      ds.water_occurrence  (0..100)
      ds.land_cover
      ds.ocean_mask        (ocean==1)
      ds.img_lp            (linear sigma0, must be >0; will be converted to dB)

    Required in args:
      args.thOccLim (low, high) e.g. (5,99)
      args.thMinSampleSize
      args.thIPrc
      args.thFrac
      args.binWidthInit
      args.codePW
      args.r0, args.c0, args.nRows, args.nCols  (0-based tiles)
      args.showProg (optional)
    """

    # tiles (0-based)
    r0 = _first_col(args.r0)
    c0 = _first_col(args.c0)
    nRows = _first_col(args.nRows)
    nCols = _first_col(args.nCols)

    nR = int(r0.shape[0])
    nC = int(c0.shape[0])

    th_low, th_high = float(args.thOccLim[0]), float(args.thOccLim[1])

    medianWater = np.full((nR, nC), np.nan, dtype=np.float64)
    stdWater = np.full((nR, nC), np.nan, dtype=np.float64)
    peakWater = np.full((nR, nC), np.nan, dtype=np.float64)
    thOcc = np.full((nR, nC), np.nan, dtype=np.float64)
    modeOcc = np.full((nR, nC), np.nan, dtype=np.float64)

    total = nR * nC

    # NOTE: we only compute per-window slices, not full arrays
    for iR in range(nR):
        for iC in range(nC):
            if getattr(args, "showProg", False):
                k = iR * nC + (iC + 1)
                print(f"\r{int(k / total * 100)}%...", end="", flush=True)

            row0 = int(r0[iR])
            col0 = int(c0[iC])
            h = int(nRows[iR])
            w = int(nCols[iC])

            # pull window into memory (numpy)
            water_prob = getattr(ds, "water_occurrence_sample", ds.water_occurrence)[row0:row0 + h, col0:col0 + w].compute()
            LCC = ds.land_cover[row0:row0 + h, col0:col0 + w].compute()
            I = ds.img_lp[row0:row0 + h, col0:col0 + w].compute()
            water_prob = water_prob.astype(np.float64, copy=False)
            water_prob[water_prob >= 255] = np.nan

            # ocean mask is optional: if ds.ocean_mask missing, treat as all non-ocean
            if hasattr(ds, "ocean_mask") and ds.ocean_mask is not None:
                isOcean = ds.ocean_mask[row0:row0 + h, col0:col0 + w].compute()
                basinMask = (isOcean != 1)
            else:
                basinMask = np.ones_like(I, dtype=bool)

            basinMask = basinMask & np.isfinite(I) & (I > 0) #& (LCC == int(args.codePW))
            if np.count_nonzero(basinMask) == 0:
                continue

            I_dB = 10.0 * np.log10(I.astype(np.float64, copy=False))
            # VH only: VV of the same window, used to screen the collected VH samples
            # VV screen of VH windows: --thMedianCapVV, defaults to --thMedianCap (off when neither is given)
            capVV = getattr(args, "thMedianCapVV", getattr(args, "thMedianCap", None))
            VV_dB = None
            if capVV is not None and getattr(ds, "img_vv", None) is not None:
                Ivv = ds.img_vv[row0:row0 + h, col0:col0 + w].compute().astype(np.float64, copy=False)
                with np.errstate(divide="ignore", invalid="ignore"):
                    VV_dB = np.where(Ivv > 0, 10.0 * np.log10(Ivv), np.nan)

            thOcc[iR, iC] = th_high
            sample0 = None
            isSample0 = None
            # median cap [dB]: once the window's sample median exceeds it,
            # stop the iteration and discard the window (off unless --thMedianCap is given)
            capDB = getattr(args, "thMedianCap", None)
            discard = False

            while thOcc[iR, iC] > th_low:
                isSample = basinMask & (water_prob >= thOcc[iR, iC])

                if sample0 is None or sample0.size == 0:
                    if np.count_nonzero(isSample) > int(args.thMinSampleSize):
                        sample0 = I_dB[isSample]
                        isSample0 = isSample
                        medianWater[iR, iC] = float(np.median(sample0))
                        if capDB is not None and medianWater[iR, iC] > float(capDB):
                            discard = True
                            break
                        if VV_dB is not None and capVV is not None and \
                                float(np.nanmedian(VV_dB[isSample])) > float(capVV):
                            args.nCapDiscardVV = getattr(args, "nCapDiscardVV", 0) + 1
                            discard = True
                            break
                    thOcc[iR, iC] -= 1
                    continue

                I_prc = float(np.percentile(sample0, float(args.thIPrc)))
                newMask = isSample & (~isSample0)
                Inew = I_dB[newMask]

                if Inew.size > 0:
                    fracHigh = float(np.count_nonzero(Inew > I_prc)) / float(Inew.size)
                    if fracHigh > float(args.thFrac):
                        medianWater[iR, iC] = float(np.median(sample0))
                        stdWater[iR, iC] = float(np.std(sample0, ddof=1))
                        thOcc[iR, iC] += 1
                        break
                    else:
                        sample0 = I_dB[isSample]
                        isSample0 = isSample
                        if capDB is not None and float(np.median(sample0)) > float(capDB):
                            discard = True
                            break
                        if VV_dB is not None and capVV is not None and \
                                float(np.nanmedian(VV_dB[isSample])) > float(capVV):
                            args.nCapDiscardVV = getattr(args, "nCapDiscardVV", 0) + 1
                            discard = True
                            break

                thOcc[iR, iC] -= 1

            if discard:
                nCapDiscard = getattr(args, "nCapDiscard", 0) + 1
                args.nCapDiscard = nCapDiscard
                medianWater[iR, iC] = np.nan
                stdWater[iR, iC] = np.nan
                thOcc[iR, iC] = np.nan
            elif sample0 is not None and sample0.size > 0:
                modeOcc[iR, iC] = _mode_0_100_int(water_prob[isSample0])
                peakWater[iR, iC] = _hist_peak(sample0, float(args.binWidthInit))
                stdWater[iR, iC] = float(np.std(sample0, ddof=1))
            else:
                thOcc[iR, iC] = np.nan

    if getattr(args, "showProg", False):
        print()

    if getattr(args, "thMedianCap", None) is not None or getattr(args, "thMedianCapVV", None) is not None:
        print(f"[select_water_tiles] windows discarded by median cap "
              f"{getattr(args, 'thMedianCap', None)} dB: {getattr(args, 'nCapDiscard', 0)}", flush=True)
        print(f"[select_water_tiles] of these, discarded by VV median of the VH samples > "
              f"{getattr(args, 'thMedianCapVV', getattr(args, 'thMedianCap', None))} dB: {getattr(args, 'nCapDiscardVV', 0)}", flush=True)
    args.nCapDiscard = 0
    args.nCapDiscardVV = 0
    maskTiles = np.isfinite(thOcc)
    r_idx, c_idx = np.where(maskTiles)

    # Selected tiles (0-based window indices)
    rWaterSeeds = r_idx.astype(np.int32)
    cWaterSeeds = c_idx.astype(np.int32)

    # Selected windows' pixel origins/sizes
    r0Sel = r0[r_idx]
    c0Sel = c0[c_idx]
    nRowsSel = nRows[r_idx]
    nColsSel = nCols[r_idx] if nCols.shape[0] == nR else nCols[c_idx]  # safe if your shapes differ

    # Flatten selected statistics (order is numpy row-major)
    setattr(ds, "r0Sel", r0Sel)
    setattr(ds, "c0Sel", c0Sel)
    setattr(ds, "nRowsSel", nRowsSel)
    setattr(ds, "nColsSel", nColsSel)
    setattr(ds, "rWaterSeeds", rWaterSeeds)
    setattr(ds, "cWaterSeeds", cWaterSeeds)
    setattr(ds, "thOcc", thOcc[maskTiles])
    setattr(ds, "modeOcc", modeOcc[maskTiles])
    setattr(ds, "medianWater", medianWater[maskTiles])
    setattr(ds, "stdWater", stdWater[maskTiles])
    setattr(ds, "peakWater", peakWater[maskTiles])

    return args, ds

def filter_windows_by_modeOcc(args, ds):
    """
    After ds has initial windows from select_water_tiles:
      ds.r0Sel, ds.c0Sel, ds.nRowsSel, ds.nColsSel
      ds.rWaterSeeds, ds.cWaterSeeds
      ds.thOcc, ds.modeOcc, ds.medianWater, ds.stdWater, ds.peakWater

    Implements:
      if nWindows < min_windowsWater: warning
      if nWindows > rec_windowsWater: find thOCCFilter then remove modeOcc <= thOCCFilter
    """
    r0Sel = np.asarray(ds.r0Sel).reshape(-1)
    nWindows = r0Sel.size
    print(f"detected {nWindows} initial windows for sampling")

    if nWindows < int(args.min_windowsWater):
        print("WARNING: insufficient initialization windows")

    if nWindows > int(args.rec_windowsWater):
        th_low, th_high = float(args.thOccLim[0]), float(args.thOccLim[1])
        modeOcc = np.asarray(ds.modeOcc).reshape(-1)

        thOCCFilter = th_low
        for t in range(int(th_high), int(th_low) - 1, -1):
            if np.sum(modeOcc > t) > int(args.rec_windowsWater):
                thOCCFilter = t
                break

        mask_remove = (modeOcc <= thOCCFilter)

        # apply remove for all associated arrays
        for name in [
            "r0Sel","c0Sel","nRowsSel","nColsSel",
            "rWaterSeeds","cWaterSeeds",
            "thOcc","modeOcc","medianWater","stdWater","peakWater"
        ]:
            v = np.asarray(getattr(ds, name)).reshape(-1)
            setattr(ds, name, v[~mask_remove])

        nWindows = np.asarray(ds.r0Sel).size

    print(f"kept {nWindows} final windows for sampling")
    return args, ds


# -----------------------------
# thresholdGMM (Python port)
# -----------------------------

def _weighted_pdf(x, w, mu, sig):
    return (w / (np.sqrt(2.0*np.pi) * sig)) * np.exp(-0.5 * ((x - mu) / sig) ** 2)

def _solve_gaussian_intersection(w1, mu1, s1, w2, mu2, s2):
    """
    Solve w1*N(mu1,s1) = w2*N(mu2,s2) in 1D.
    Returns a threshold x (standardized space). Prefer solution between means.
    """
    # log form:
    # log(w1/s1) - (x-mu1)^2/(2s1^2) = log(w2/s2) - (x-mu2)^2/(2s2^2)
    # Rearranged to quadratic ax^2 + bx + c = 0
    a = (1.0/(2*s2*s2)) - (1.0/(2*s1*s1))
    b = (mu1/(s1*s1)) - (mu2/(s2*s2))
    c = (mu2*mu2/(2*s2*s2)) - (mu1*mu1/(2*s1*s1)) + np.log((w2*s1)/(w1*s2))

    if np.isclose(a, 0.0):
        # linear
        if np.isclose(b, 0.0):
            return 0.5*(mu1+mu2)
        return -c / b

    disc = b*b - 4*a*c
    if disc < 0:
        return 0.5*(mu1+mu2)

    r1 = (-b + np.sqrt(disc)) / (2*a)
    r2 = (-b - np.sqrt(disc)) / (2*a)

    lo, hi = (min(mu1, mu2), max(mu1, mu2))
    cand = []
    if lo <= r1 <= hi: cand.append(r1)
    if lo <= r2 <= hi: cand.append(r2)

    if len(cand) == 1:
        return cand[0]
    if len(cand) == 2:
        # choose the one with higher average pdf (same spirit as MATLAB picks higher density)
        p1 = (_weighted_pdf(cand[0], w1, mu1, s1) + _weighted_pdf(cand[0], w2, mu2, s2)) / 2.0
        p2 = (_weighted_pdf(cand[1], w1, mu1, s1) + _weighted_pdf(cand[1], w2, mu2, s2)) / 2.0
        return cand[int(p2 > p1)]
    # if none between means, take the root closer to midpoint
    mid = 0.5*(mu1+mu2)
    return r1 if abs(r1-mid) < abs(r2-mid) else r2


def threshold_gmm_window(I_lin, probW, thProb, waterOnly=False, excl=None):
    """
    Equivalent to thresholdGMM(filePol,fileProb,thProb,r0,c0,nRows,nCols,waterOnly,false)
    but takes arrays already cropped to one window.

    Inputs:
      I_lin: numpy 2D, linear backscatter (>0)
      probW: numpy 2D or None, water occurrence 0..100
      thProb: float threshold (e.g., thOcc[w])
      waterOnly: bool (MATLAB worker passes false)

    Outputs:
      th (Iu), pc (2,), mu (2,), sigma (2,), RH (float)
      If insufficient samples: return NaNs.
    """
    I = np.asarray(I_lin, dtype=np.float64)
    basinMask0 = np.isfinite(I) & (I > 0) & (~np.isinf(I))

    if probW is not None:
        p = np.asarray(probW, dtype=np.float64)
        basinMask = basinMask0 & (p >= float(thProb))
    else:
        basinMask = basinMask0

    if np.count_nonzero(basinMask) == 0:
        return np.nan, np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), np.nan

    if not waterOnly:
        rr, cc = np.where(basinMask)
        minRow, maxRow = rr.min(), rr.max()
        minCol, maxCol = cc.min(), cc.max()
        hH = int(round((maxRow - minRow) / 2.0))
        hW = int(round((maxCol - minCol) / 2.0))
        rowTop = max(0, minRow - hH)
        rowBtm = min(I.shape[0] - 1, maxRow + hH)
        colLeft = max(0, minCol - hW)
        colRight = min(I.shape[1] - 1, maxCol + hW)
        I0 = I[rowTop:rowBtm+1, colLeft:colRight+1]
        valid0 = np.isfinite(I0) & (~np.isinf(I0)) & (I0 > 0)
        if excl is not None:
            # strict sampling: drop ocean / ocean-connected water from the GMM box
            valid0 = valid0 & ~np.asarray(excl)[rowTop:rowBtm+1, colLeft:colRight+1]
        vec = I0[valid0]
    else:
        vec = I[basinMask]

    if vec.size < 100:
        return np.nan, np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), np.nan

    I_db = 10.0 * np.log10(vec)
    I_mean = float(np.mean(I_db))
    I_std = float(np.std(I_db, ddof=1))
    if I_std == 0:
        return np.nan, np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), np.array([np.nan, np.nan]), np.nan

    Z = (I_db - I_mean) / I_std
    Z = Z.reshape(-1, 1)

    gmm = GaussianMixture(
        n_components=2,
        max_iter=1000,
        reg_covar=1e-6,
        n_init=20,
        covariance_type="full",
        random_state=0
    )
    gmm.fit(Z)

    mu_std = gmm.means_.flatten()
    sig_std = np.sqrt(gmm.covariances_.flatten())
    pc = gmm.weights_.flatten()

    # sort by mean
    order = np.argsort(mu_std)
    mu_std = mu_std[order]
    sig_std = sig_std[order]
    pc = pc[order]

    # intersection in standardized space
    x_th = _solve_gaussian_intersection(pc[0], mu_std[0], sig_std[0], pc[1], mu_std[1], sig_std[1])

    mu = mu_std * I_std + I_mean
    sigma = sig_std * I_std
    th = x_th * I_std + I_mean  # Iu in dB

    # RH computation: thDensity / peakDensity
    # MATLAB: histogram(I,50,'Normalization','pdf'), peakDensity = max(hist.Values)
    counts, edges = np.histogram(I_db, bins=50, density=True)
    peakDensity = float(np.max(counts)) if counts.size else np.nan

    f1 = _weighted_pdf(x_th, pc[0], mu_std[0], sig_std[0])
    f2 = _weighted_pdf(x_th, pc[1], mu_std[1], sig_std[1])
    thDensity = (f1 + f2) / I_std  # match MATLAB /I_std scaling
    RH = float(thDensity / peakDensity) if (peakDensity and np.isfinite(peakDensity)) else np.nan

    return float(th), pc.astype(np.float64), mu.astype(np.float64), sigma.astype(np.float64), RH


# -----------------------------
# Worker task (init_find_bimod_th_worker equivalent)
# -----------------------------

def _init_bimod_one_window_from_bbox(args,
                                    img_bbox, wo_bbox,
                                    r_min, c_min,
                                    thOcc, r0, c0, nRows, nCols, w):
    rr0 = int(r0) - int(r_min)
    cc0 = int(c0) - int(c_min)

    I_lin = img_bbox[rr0:rr0 + int(nRows), cc0:cc0 + int(nCols)]
    probW = wo_bbox [rr0:rr0 + int(nRows), cc0:cc0 + int(nCols)]

    Iu, pc, mu, sigma, RH = threshold_gmm_window(I_lin, probW, float(thOcc), waterOnly=False)

    maskValid, AD = validate_gmm(
        RH, pc, mu, sigma, Iu,
        thPC=tuple(args.thPC),
        thAD=float(args.thAD),
        thRH=float(args.thRH),
        thDist2Mean=float(args.thDist2Mean),
        separately=True
    )

    return {
        "w": int(w),
        "Iu": Iu,
        "pc": pc,
        "mu": mu,
        "sigma": sigma,
        "RH": RH,
        "AD": AD,
        "valid": bool(maskValid),
    }


def run_init_bimodality_dask(args, ds):
    r0s = np.asarray(ds.r0Sel).astype(np.int64).ravel()
    c0s = np.asarray(ds.c0Sel).astype(np.int64).ravel()
    nrs = np.asarray(ds.nRowsSel).astype(np.int64).ravel()
    ncs = np.asarray(ds.nColsSel).astype(np.int64).ravel()
    ths = np.asarray(ds.thOcc).astype(np.float64).ravel()

    nWindows = int(r0s.size)
    if nWindows == 0:
        return args, ds

    r_min = int(r0s.min())
    c_min = int(c0s.min())
    r_max = int((r0s + nrs).max())
    c_max = int((c0s + ncs).max())

    img_bbox = ds.img_lp[r_min:r_max, c_min:c_max].compute()
    wo_bbox = getattr(ds, "water_occurrence_sample", ds.water_occurrence)[r_min:r_max, c_min:c_max].compute()
    excl_all = getattr(ds, "sample_exclusion", None)
    excl_bbox = None if excl_all is None else np.asarray(excl_all)[r_min:r_max, c_min:c_max]
    strict = str(getattr(args, "strictSample", False)).lower() in ("true", "1", "yes", "y")
    nWinExcl = 0
    print(f"[run_init_bimodality] strictSample={strict}", flush=True)

    print("[run_init_bimodality] start serial windows (NO DASK)", flush=True)
    import time

    results = []
    t0 = time.perf_counter()

    log_every = 20
    # slow_warn_s = 30
    # topk_track = 5

    # slowest = []

    for w in range(nWindows):
        t_w0 = time.perf_counter()

        thOcc = float(ths[w])
        r0 = int(r0s[w]); c0 = int(c0s[w])
        nRows = int(nrs[w]); nCols = int(ncs[w])

        rr0 = r0 - r_min
        cc0 = c0 - c_min
        I_lin = img_bbox[rr0:rr0+nRows, cc0:cc0+nCols]
        probW = wo_bbox [rr0:rr0+nRows, cc0:cc0+nCols]
        excl_w = None if excl_bbox is None else excl_bbox[rr0:rr0+nRows, cc0:cc0+nCols]
        if excl_w is not None and excl_w.any():
            nWinExcl += 1

        t_g0 = time.perf_counter()
        Iu, pc, mu, sigma, RH = threshold_gmm_window(I_lin, probW, thOcc, waterOnly=False,
                                                     excl=excl_w if strict else None)
        t_g1 = time.perf_counter()

        t_v0 = time.perf_counter()
        maskValid, AD = validate_gmm(
            RH, pc, mu, sigma, Iu,
            thPC=tuple(args.thPC),
            thAD=float(args.thAD),
            thRH=float(args.thRH),
            thDist2Mean=float(args.thDist2Mean),
            separately=True
        )
        t_v1 = time.perf_counter()

        t_w1 = time.perf_counter()
        dt = t_w1 - t_w0
        dt_gmm = t_g1 - t_g0
        dt_val = t_v1 - t_v0

        results.append({
            "w": w,
            "Iu": Iu,
            "pc": pc,
            "mu": mu,
            "sigma": sigma,
            "RH": RH,
            "AD": AD,
            "valid": bool(maskValid),

            # --- optional profiling fields ---
            "dt_total": dt,
            "dt_gmm": dt_gmm,
            "dt_val": dt_val,
            "r0": r0, "c0": c0, "nRows": nRows, "nCols": nCols, "thOcc": thOcc
        })

        # slowest.append((dt, w))
        # slowest.sort(reverse=True)
        # if len(slowest) > topk_track:
        #     slowest = slowest[:topk_track]

        if (w + 1) % log_every == 0:
            elapsed = time.perf_counter() - t0
            print(f"[run_init_bimodality] {w+1}/{nWindows} done | elapsed={elapsed:.1f}s | last={dt:.3f}s (gmm={dt_gmm:.3f}s, val={dt_val:.3f}s)",
              flush=True)

        # if dt > slow_warn_s:
        #     print(f"[run_init_bimodality][SLOW] w={w} dt={dt:.3f}s (gmm={dt_gmm:.3f}s, val={dt_val:.3f}s) "
        #           f"size={nRows}x{nCols} r0,c0=({r0},{c0}) thOcc={thOcc:.3f}",
        #           flush=True)

    elapsed_all = time.perf_counter() - t0
    # print(f"[run_init_bimodality] serial windows finished. total_elapsed={elapsed_all:.1f}s", flush=True)
    # print("[run_init_bimodality] top slowest windows:", flush=True)
    # for dt, w in slowest:
    #     r = results[w]
    #     print(f"  w={w:4d} dt={dt:.3f}s (gmm={r['dt_gmm']:.3f}s, val={r['dt_val']:.3f}s) "
    #           f"size={r['nRows']}x{r['nCols']} r0,c0=({r['r0']},{r['c0']}) thOcc={r['thOcc']:.3f}",
    #           flush=True)

    print(f"[run_init_bimodality] windows containing excluded (ocean / ocean-connected) pixels: "
          f"{nWinExcl}/{nWindows}; excluded from GMM: {strict}", flush=True)
    Iu = np.full((nWindows,), np.nan, dtype=np.float64)
    RH = np.full((nWindows,), np.nan, dtype=np.float64)
    AD = np.full((nWindows,), np.nan, dtype=np.float64)
    pc = np.full((nWindows, 2), np.nan, dtype=np.float64)
    mu = np.full((nWindows, 2), np.nan, dtype=np.float64)
    sigma = np.full((nWindows, 2), np.nan, dtype=np.float64)
    valid = np.zeros((nWindows,), dtype=bool)

    for r in results:
        w = int(r["w"])
        Iu[w] = float(r["Iu"]) if np.isfinite(r["Iu"]) else np.nan
        RH[w] = float(r["RH"]) if np.isfinite(r["RH"]) else np.nan
        AD[w] = float(r["AD"]) if np.isfinite(r["AD"]) else np.nan
        pc[w, :] = np.asarray(r["pc"], dtype=np.float64).reshape(2)
        mu[w, :] = np.asarray(r["mu"], dtype=np.float64).reshape(2)
        sigma[w, :] = np.asarray(r["sigma"], dtype=np.float64).reshape(2)
        valid[w] = bool(r["valid"])

    maskIuReal = np.isfinite(Iu)
    maskKeep = maskIuReal

    mu1 = mu[:, 0]

    for name, arr in [
        ("thOcc", np.asarray(ds.thOcc).reshape(-1)),
        ("r0Sel", np.asarray(ds.r0Sel).reshape(-1)),
        ("c0Sel", np.asarray(ds.c0Sel).reshape(-1)),
        ("nRowsSel", np.asarray(ds.nRowsSel).reshape(-1)),
        ("nColsSel", np.asarray(ds.nColsSel).reshape(-1)),
        ("peakWater", np.asarray(ds.peakWater).reshape(-1)),
        ("medianWater", np.asarray(ds.medianWater).reshape(-1)),
        ("stdWater", np.asarray(ds.stdWater).reshape(-1)),
        ("rWaterSeeds", np.asarray(ds.rWaterSeeds).reshape(-1)),
        ("cWaterSeeds", np.asarray(ds.cWaterSeeds).reshape(-1)),
    ]:
        setattr(ds, name, arr[maskKeep])

    ds.mu1 = mu1[maskKeep]
    ds.Iu = Iu[maskKeep]
    ds.pc = pc[maskKeep, :]
    ds.mu = mu[maskKeep, :]
    ds.sigma = sigma[maskKeep, :]
    ds.RH = RH[maskKeep]
    ds.AD = AD[maskKeep]
    ds.valid_bimod = valid[maskKeep]

    return args, ds


# -----------------------------
# kmeans categorization (MATLAB: kmeans(peakWater,nWaterClasses))
# -----------------------------

def categorize_water_classes(args, ds):
    """
    MATLAB:
      [idx,C]=kmeans(peakWater,nWaterClasses);
      remove classes with ratio < 1/nWaterClasses/2
      keep categorized SBA data in memory
    """
    peak = np.asarray(ds.peakWater).reshape(-1, 1)
    nWaterClasses = int(getattr(args, "nWaterClasses", 5))

    if peak.shape[0] == 0:
        raise RuntimeError("No windows left before kmeans categorization.")

    nWaterClasses = min(nWaterClasses, peak.shape[0], np.unique(peak).size)
    if nWaterClasses < 1:
        raise RuntimeError("Not enough valid peakWater samples for kmeans.")

    km = KMeans(n_clusters=nWaterClasses, n_init=20, random_state=0)
    idx0 = km.fit_predict(peak)  # 0..k-1
    C0 = km.cluster_centers_.flatten()

    # class ratios
    counts = np.bincount(idx0, minlength=nWaterClasses).astype(np.float64)
    ratio = counts / float(idx0.size)

    # remove classes with too few windows
    class2remove = ratio < (1.0 / nWaterClasses / 2.0)
    keep_mask = ~np.isin(idx0, np.where(class2remove)[0])

    # apply keep
    for name in ["mu1","r0Sel","c0Sel","nRowsSel","nColsSel","thOcc","Iu","peakWater","medianWater","stdWater"]:
        v = np.asarray(getattr(ds, name)).reshape(-1)
        setattr(ds, name, v[keep_mask])

    # recompute idx/C on remaining windows (MATLAB shrinks C and idx)
    peak2 = np.asarray(ds.peakWater).reshape(-1, 1)
    nWaterClasses2 = int(np.unique(idx0[keep_mask]).size)
    # We keep original cluster IDs but compress to 1..K like MATLAB idx
    uniq = np.unique(idx0[keep_mask])
    remap = {old: i+1 for i, old in enumerate(uniq)}  # MATLAB style 1..K
    idx = np.array([remap[i] for i in idx0[keep_mask]], dtype=np.int32)
    C = np.array([C0[i] for i in uniq], dtype=np.float64)

    args.nWaterClasses = int(nWaterClasses2)
    nWindows = int(np.asarray(ds.thOcc).size)
    print(f"kept {nWindows} final windows of the major classes for sampling")

    ds.idx = idx
    ds.C = C

    return args, ds


def findRange_bimodality(args, ds):
    """
      load/save the initial selection as NPZ only when useSBACache=True
    Uses ds.* already loaded by Load_Data.
    """

    # defaults (same as your snippet)
    args.thOccLim = getattr(args, "thOccLim", (5, 99))
    args.codePW = getattr(args, "codePW", 80)
    args.thMinSampleSize = getattr(args, "thMinSampleSize", 500)
    args.thIPrc = getattr(args, "thIPrc", 50)
    args.thFrac = getattr(args, "thFrac", 1 - args.thIPrc / 100.0 + 0.1)
    args.binWidthInit = getattr(args, "binWidthInit", 0.2)
    
    # pick a small patch from the center
    #rows, cols = ds.img_lp.shape
    #r0 = rows//2
    #c0 = cols//2
    #H = 512
    #W = 512

    #I_patch = ds.img_lp[r0:r0+H, c0:c0+W].compute()
    #P_patch = ds.water_occurrence[r0:r0+H, c0:c0+W].compute()
    #L_patch = ds.land_cover[r0:r0+H, c0:c0+W].compute()
    #O_patch = ds.ocean_mask[r0:r0+H, c0:c0+W].compute() if hasattr(ds, "ocean_mask") else None

    #print("img_lp: min/max/finite_ratio/>0_ratio",
    #      np.nanmin(I_patch), np.nanmax(I_patch),
    #      np.isfinite(I_patch).mean(),
    #      (I_patch>0).mean())

    #print("water_occurrence: min/max/unique_sample",
    #      np.nanmin(P_patch), np.nanmax(P_patch),
    #      np.unique(P_patch[~np.isnan(P_patch)])[:20])

    #print("land_cover: unique_sample",
    #      np.unique(L_patch[~np.isnan(L_patch)])[:30])

    #if O_patch is not None:
    #    vals, cnts = np.unique(O_patch[~np.isnan(O_patch)], return_counts=True)
    #    print("ocean_mask unique counts (sample patch):", dict(zip(vals.tolist(), cnts.tolist())))

    if not getattr(args, "fileSBAInit", None):
        if getattr(args, "dirTempPol", None):
            args.fileSBAInit = os.path.join(args.dirTempPol, "SBAInit.npz")
        elif getattr(args, "dirOut", None):
            args.fileSBAInit = os.path.join(args.dirOut, "SBAInit.npz")
        elif getattr(args, "OUT_PATH", None):
            args.fileSBAInit = os.path.join(args.OUT_PATH, "SBAInit.npz")
        else:
            raise ValueError("Need args.fileSBAInit or one of args.dirTempPol / args.dirOut / args.OUT_PATH")

    cache_fields = [
        "r0Sel", "c0Sel", "nRowsSel", "nColsSel",
        "rWaterSeeds", "cWaterSeeds",
        "thOcc", "modeOcc", "medianWater", "stdWater", "peakWater",
    ]
    use_cache = bool(getattr(args, "useSBACache", False))

    if use_cache and os.path.exists(args.fileSBAInit):
        with np.load(args.fileSBAInit, allow_pickle=False) as cached:
            missing = [name for name in cache_fields if name not in cached]
            if missing:
                raise ValueError(
                    f"Incomplete SBA cache {args.fileSBAInit}; missing: {missing}"
                )
            for name in cache_fields:
                setattr(ds, name, np.asarray(cached[name]).squeeze())
        print(f"loaded SBA cache: {args.fileSBAInit}", flush=True)
    else:
        args, ds = select_water_tiles(args, ds)
        if use_cache:
            os.makedirs(os.path.dirname(args.fileSBAInit) or ".", exist_ok=True)
            np.savez_compressed(
                args.fileSBAInit,
                **{name: np.asarray(getattr(ds, name)) for name in cache_fields},
            )
            print(f"saved SBA cache: {args.fileSBAInit}", flush=True)

    nWindows = int(np.size(getattr(ds, "r0Sel", np.array([]))))
    print(f"detected {nWindows} initial windows for sampling")

    return args, ds


def createSampleMapSBA(
    fileSampleMap: str | None,
    ds,
    thProb,      # per-window array, same length as r0/c0
    r0, c0,      # per-window pixel offsets (0-based)
    nRows, nCols,# per-window sizes
    Iu,          # per-window Iu threshold in dB (NaN -> inf)
    showProg: bool = False,
    ref_raster_path: str | None = None,  # to fetch transform/crs/shape
    write_sample_map: bool = False,
):
    """
    Returns:
      pol_water: 1D numpy array of linear I values sampled from all windows.

    Notes:
      - Always returns the sampled intensities in memory.
      - Optionally writes a diagnostic uint8 GeoTIFF sample map:
          1 = sample pixel
          0 = evaluated but not sample (inside written windows)
          255 = nodata elsewhere (not touched)
      - Uses ds.img_lp and ds.water_occurrence (dask arrays). Each window slice is .compute().
    """

    r0 = np.asarray(r0).reshape(-1)
    c0 = np.asarray(c0).reshape(-1)
    nRows = np.asarray(nRows).reshape(-1)
    nCols = np.asarray(nCols).reshape(-1)
    thProb = np.asarray(thProb).reshape(-1)
    Iu = np.asarray(Iu).reshape(-1)

    nWindows = int(r0.size)
    if not (c0.size == nWindows == nRows.size == nCols.size == thProb.size == Iu.size):
        raise ValueError("Window arrays must have the same length.")

    # MATLAB: Iu(isnan(Iu)) = inf
    Iu = Iu.copy()
    Iu[np.isnan(Iu)] = np.inf

    dst = None
    if write_sample_map:
        if not fileSampleMap:
            raise ValueError("fileSampleMap is required when write_sample_map=True.")
        if ref_raster_path is None:
            raise ValueError("ref_raster_path is required when write_sample_map=True.")

        with rasterio.open(ref_raster_path) as ref:
            rowsImage, colsImage = ref.height, ref.width
            transform = ref.transform
            crs = ref.crs

        os.makedirs(os.path.dirname(fileSampleMap) or ".", exist_ok=True)
        if os.path.exists(fileSampleMap):
            os.remove(fileSampleMap)

        profile = {
            "driver": "GTiff",
            "height": rowsImage,
            "width": colsImage,
            "count": 1,
            "dtype": "uint8",
            "crs": crs,
            "transform": transform,
            "nodata": 255,
            "compress": "deflate",
            "tiled": True,
            "blockxsize": 256,
            "blockysize": 256,
        }
        dst = rasterio.open(fileSampleMap, "w", **profile)
        dst.write(np.full((rowsImage, colsImage), 255, dtype=np.uint8), 1)

    try:
        pol_list = []

        for w in range(nWindows):
            if showProg:
                prog = (w + 1) / nWindows
                print(f"\r{int(prog*100)}%...", end="", flush=True)

            rr = int(r0[w]); cc = int(c0[w])
            hh = int(nRows[w]); ww = int(nCols[w])

            # slice from dask arrays -> numpy
            I_view = ds.img_lp[rr:rr + hh, cc:cc + ww]
            water_view = getattr(ds, "water_occurrence_sample", ds.water_occurrence)[rr:rr + hh, cc:cc + ww]
            I, water_prob = dask.compute(I_view, water_view)

            # MATLAB condition: water_prob > thProb(w) & I>0 & I_dB < Iu(w)
            I = np.asarray(I, dtype=np.float64)
            water_prob = np.asarray(water_prob, dtype=np.float64)
            water_prob[water_prob >= 255] = np.nan

            # avoid log10 warnings
            valid_I = np.isfinite(I) & (I > 0)
            I_dB = np.full_like(I, np.nan, dtype=np.float64)
            I_dB[valid_I] = 10.0 * np.log10(I[valid_I])

            isSample = (water_prob > float(thProb[w])) & valid_I & (I_dB < float(Iu[w]))

            if np.any(isSample):
                pol_list.append(I[isSample].astype(np.float64, copy=False))

            if dst is not None:
                # write window: 0/1 inside this window, leave others as nodata
                win = Window(col_off=cc, row_off=rr, width=ww, height=hh)
                dst.write(isSample.astype(np.uint8), 1, window=win)

        if showProg:
            print()
    finally:
        if dst is not None:
            dst.close()

    if len(pol_list) == 0:
        return np.array([], dtype=np.float64)
    return np.concatenate(pol_list, axis=0)


def findInitDist(
    I: np.ndarray,
    muGaussian,
    sigmaGaussian,
    Iu,
    maxENL: float,
):
    """
    MATLAB:
      [sigma2, ENLa, mKLD, mNSE, mR2, thProb, binWidth] = findInitDist(I, muGaussian, sigmaGaussian, Iu, maxENL)

    Notes
    -----
    - I is linear-domain intensity samples (NOT dB).
    - muGaussian and sigmaGaussian are in dB domain in the original workflow.
    - Iu is provided in dB in your call site (you pass `inf` sometimes).
      In MATLAB they do: Iu = 10^(Iu/10) at the beginning.
    - binWidth is percentile(I, 5) in MATLAB.
    - Two modes:
        mode=1 if accLeft2Peak < 0.1: ENLs=0.2:0.1:1.5, anchor sigma2 from mu/sigma
        mode=2 else: ENLs=1.1:0.1:maxENL, anchor sigma2 from peak position ratio
    - scoring: maximize (1 - KLD + NSE + r^2)
    """
    I = np.asarray(I, dtype=float)
    I = I[np.isfinite(I)]
    if I.size == 0:
        return float("nan"), float("nan"), float("inf"), float("-inf"), 0.0, float("nan"), float("nan")

    # MATLAB: binWidth = prctile(I, 5)
    binWidth = float(np.percentile(I, 5))
    if not np.isfinite(binWidth) or binWidth <= 0:
        # fallback: small positive bin width
        binWidth = float(np.maximum(np.std(I) / 50.0, 1e-6))

    # build histogram to find peak location
    # use bins anchored at min(I) for stability, with fixed binWidth
    i_min = float(np.min(I))
    i_max = float(np.max(I))
    n_bins = int(np.ceil((i_max - i_min) / binWidth)) + 1
    if n_bins < 3:
        n_bins = 3
    edges = i_min + binWidth * np.arange(n_bins + 1, dtype=float)
    hist_prob, bin_edges = np.histogram(I, bins=edges, density=False)
    hist_prob = hist_prob.astype(float)
    hist_prob = hist_prob / np.sum(hist_prob) if np.sum(hist_prob) > 0 else hist_prob

    if hist_prob.size == 0:
        return float("nan"), float("nan"), float("inf"), float("-inf"), 0.0, float("nan"), float("nan")

    locPeaks = int(np.argmax(hist_prob))  # peak bin index
    accLeft2Peak = float(np.sum(hist_prob[: locPeaks + 1]))

    if accLeft2Peak < 0.1:
        ENLs = np.arange(0.2, 1.5 + 1e-12, 0.1)
        mode = 1
    else:
        ENLs = np.arange(1.1, float(maxENL) + 1e-12, 0.1)
        mode = 2

    nLooks = ENLs.size
    KLDs = np.full(nLooks, np.inf, dtype=float)
    NSEs = np.full(nLooks, -np.inf, dtype=float)
    Rs = np.zeros(nLooks, dtype=float)
    thProbs = np.zeros(nLooks, dtype=float)

    # MATLAB: Iu=10^(Iu/10); then mean(muGaussian), mean(sigmaGaussian)
    if np.isfinite(Iu):
        Iu_lin = 10.0 ** (float(Iu) / 10.0)
    else:
        Iu_lin = float("inf")

    muG = float(np.mean(muGaussian))
    sigG = float(np.mean(sigmaGaussian))

    C = np.full(nLooks, np.nan, dtype=float)

    if mode == 1:
        # MATLAB:
        # sigma2 = 10^(mu/10) * exp(sigma^2*(log(10))^2/200)
        sigma2_anchor = (10.0 ** (muG / 10.0)) * math.exp((sigG**2) * (math.log(10.0) ** 2) / 200.0)
        C[:] = sigma2_anchor

        for i, ENL in enumerate(ENLs):
            if np.isfinite(Iu_lin):
                Xu = 2.0 * ENL * Iu_lin / sigma2_anchor
                thProbs[i] = float(chi2.cdf(Xu, df=2.0 * ENL))
            else:
                thProbs[i] = 0.99

            KLDs[i], _, _, Rs[i], NSEs[i] = KLD_chi2_frm_sample(
                I=I,
                sigma2=sigma2_anchor,
                interval=binWidth,
                n=float(ENL),
                p=float(thProbs[i]),
                trailing=3,
                real2theo=False,
                out_figure=None,
            )

    else:
        # MATLAB:
        # Ip = (edges(locPeaks)+edges(locPeaks+1))/2
        # XPeak = 2*ENL-2
        # C = 2*Ip*ENL/XPeak
        Ip = 0.5 * (bin_edges[locPeaks] + bin_edges[locPeaks + 1])

        for i, ENL in enumerate(ENLs):
            XPeak = 2.0 * ENL - 2.0
            if XPeak <= 0:
                # avoid invalid
                C[i] = np.nan
                KLDs[i] = np.inf
                NSEs[i] = -np.inf
                Rs[i] = 0.0
                thProbs[i] = 0.99 if not np.isfinite(Iu_lin) else np.nan
                continue

            C[i] = 2.0 * Ip * ENL / XPeak

            if np.isfinite(Iu_lin):
                Xu = 2.0 * ENL * Iu_lin / C[i]
                thProbs[i] = float(min(0.99, chi2.cdf(Xu, df=2.0 * ENL)))
            else:
                thProbs[i] = 0.99

            KLDs[i], _, _, Rs[i], NSEs[i] = KLD_chi2_frm_sample(
                I=I,
                sigma2=float(C[i]),
                interval=binWidth,
                n=float(ENL),
                p=float(thProbs[i]),
                trailing=3,
                real2theo=False,
                out_figure=None,
            )

    # MATLAB:
    # [maxScore,maxInd]=max(1-KLDs+NSEs+Rs.^2);
    scores = (1.0 - KLDs) + NSEs + (Rs ** 2)
    maxInd = int(np.nanargmax(scores)) if np.any(np.isfinite(scores)) else 0

    mKLD = float(KLDs[maxInd])
    mNSE = float(NSEs[maxInd])
    mR2 = float(Rs[maxInd] ** 2)
    ENLa = float(ENLs[maxInd])
    sigma2_best = float(C[maxInd])
    thProb_best = float(thProbs[maxInd])

    return sigma2_best, ENLa, mKLD, mNSE, mR2, thProb_best, binWidth


def generate_initial_sample_maps(
    args,
    ds,
    fileSampleMap_root: str,
    dirTempPol: str,
    maxENL: float,
    thKLD: float,
    thNSE: float,
    thR2: float,
    save_sample_map: bool = False,
    save_sample_dist: bool = False,
    showProg: bool = False,
):
    """
    Key steps per category:
      1) createSampleMapSBA -> pol_water (linear)
      2) estimate mu/sigma in dB
      3) findInitDist -> sigma2, n_est, scores, thProb, binWidth
      4) KLD_chi2_frm_sample (optional figure)
      5) remove invalid categories by thresholds from the fitted distributions
         and delete their sample files
    """
    print("generating the initial sample mask")

    cat = np.asarray(ds.idx).reshape(-1)
    ucat = np.unique(cat)
    nCats = int(ucat.size)

    pol_water_by_cat = [None] * nCats

    sigma2 = np.full(nCats, np.nan, dtype=float)
    n_est = np.full(nCats, np.nan, dtype=float)
    binWidth = np.full(nCats, np.nan, dtype=float)
    mKLD = np.full(nCats, np.nan, dtype=float)
    mNSE = np.full(nCats, np.nan, dtype=float)
    mR2 = np.full(nCats, np.nan, dtype=float)
    thProb = np.full(nCats, np.nan, dtype=float)

    for i, cat_id in enumerate(ucat, start=1):
        maskCat = (cat == cat_id)

        r0Cat = np.asarray(ds.r0Sel).reshape(-1)[maskCat]
        c0Cat = np.asarray(ds.c0Sel).reshape(-1)[maskCat]
        nRowsCat = np.asarray(ds.nRowsSel).reshape(-1)[maskCat]
        nColsCat = np.asarray(ds.nColsSel).reshape(-1)[maskCat]
        thOccCat = np.asarray(ds.thOcc).reshape(-1)[maskCat]
        IuCat = np.asarray(ds.Iu).reshape(-1)[maskCat]

        fileSampleMap = f"{fileSampleMap_root}{i}.tif"
        fileSampleDist = os.path.join(dirTempPol, f"SampleDist_{i}.png")

        # 1) sample map + pol_water
        pol_water = createSampleMapSBA(
            fileSampleMap=fileSampleMap if save_sample_map else None,
            ds=ds,
            thProb=thOccCat,
            r0=r0Cat, c0=c0Cat,
            nRows=nRowsCat, nCols=nColsCat,
            Iu=IuCat,
            showProg=showProg,
            ref_raster_path=args.filepath[0],
            write_sample_map=save_sample_map,
        )

        pol_water_by_cat[i - 1] = pol_water

        # 2) dB
        pol_water_dB = 10.0 * np.log10(pol_water)
        muGau1 = float(np.mean(pol_water_dB))
        sigmaGau1 = float(np.std(pol_water_dB, ddof=1))  # MATLAB std 默认 ddof=1

        # 3) initialize distribution
        sigma2_i, n_est_i, mKLD_i, mNSE_i, mR2_i, thProb_i, binWidth_i = findInitDist(
            I=pol_water,
            muGaussian=muGau1,
            sigmaGaussian=sigmaGau1,
            Iu=np.inf,
            maxENL=maxENL,
        )

        sigma2[i - 1] = sigma2_i
        n_est[i - 1] = n_est_i
        mKLD[i - 1] = mKLD_i
        mNSE[i - 1] = mNSE_i
        mR2[i - 1] = mR2_i
        thProb[i - 1] = thProb_i
        binWidth[i - 1] = binWidth_i

        # 4) save (optional)
        if save_sample_dist:
            KLD_chi2_frm_sample(
                I=pol_water,
                sigma2=sigma2_i,
                interval=binWidth_i,
                n=n_est_i,
                p=thProb_i,
                trailing=3,
                real2theo=False,
                out_figure=fileSampleDist,
            )

    # === remove categories with low statistics ===
    maskInvalidCat = (mKLD > thKLD) | (mNSE < thNSE) | (mR2 < thR2)
    keepCat = ~maskInvalidCat

    if not np.any(keepCat):
        raise RuntimeError("No initial water distribution passed the category quality thresholds.")

    indRemove = np.where(maskInvalidCat)[0]  # 0-based indices
    for idx0 in indRemove:
        i = idx0 + 1
        fileSampleMap = f"{fileSampleMap_root}{i}.tif"
        fileSampleDist = os.path.join(dirTempPol, f"SampleDist_{i}.png")
        if os.path.exists(fileSampleMap):
            os.remove(fileSampleMap)
        if os.path.exists(fileSampleDist):
            os.remove(fileSampleDist)

    return {
        "pol_water_by_cat": [pol_water_by_cat[i] for i in np.flatnonzero(keepCat)],
        "sigma2": sigma2[keepCat],
        "n_est": n_est[keepCat],
        "binWidth": binWidth[keepCat],
        "mKLD": mKLD[keepCat],
        "mNSE": mNSE[keepCat],
        "mR2": mR2[keepCat],
        "thProb": thProb[keepCat],
        "maskInvalidCat": maskInvalidCat,
        "ucat": ucat[keepCat],
    }


@tim
def optimizeDist6(args, ds):
    # SBA init selection (only step a)
    args, ds = findRange_bimodality(args, ds)

    # 1) filter windows by modeOcc + count rules
    args, ds = filter_windows_by_modeOcc(args, ds)

    use_sba_cache = bool(getattr(args, "useSBACache", False))
    print(f"[optimizeDist6] useSBACache={use_sba_cache}", flush=True)

    # 2) run init bimodality GMM per window
    args, ds = run_init_bimodality_dask(args, ds)

    # 3) categorize by peakWater (kmeans) + remove tiny classes + save Cat
    args, ds = categorize_water_classes(args, ds)

    # 4) per-category sample map + init dist fitting + category screening
    fileSampleMap_root = os.path.join(args.dirTempPol, "SampleMap_")

    out = generate_initial_sample_maps(
        args=args,
        ds=ds,
        fileSampleMap_root=fileSampleMap_root,
        dirTempPol=args.dirTempPol,
        maxENL=args.maxENL,
        thKLD=args.thKLD,
        thNSE=args.thNSE,
        thR2=args.thR2,
        save_sample_map=args.writeSampleMap,
        save_sample_dist=getattr(args, "writeSampleDist", False),
        showProg=args.showProg,
    )

    ds.sigma2 = out["sigma2"]
    ds.n_est = out["n_est"]
    ds.binWidth = out["binWidth"]
    ds.mKLD = out["mKLD"]
    ds.mNSE = out["mNSE"]
    ds.mR2 = out["mR2"]
    ds.thProb = out["thProb"]
    ds.maskInvalidCat = out["maskInvalidCat"]
    ds.ucat = out["ucat"]
    ds.pol_water_by_cat = out["pol_water_by_cat"]

    return args, ds


def _block_col(x, which: int):
    """
    which=0 -> read window (with overlap)
    which=1 -> process window (core block)
    if x is 1D already, return as-is.
    """
    x = np.asarray(x)
    if x.ndim == 2:
        return x[:, which]
    return x


def dist_th_window_batch_worker(
    args,
    windows,
    sigma2,
    ENL,
    binW,
    thProbs,
    Iu_global,
    meanTransact_global,
):
    """Evaluate a small group of adjacent windows inside one Dask task."""
    return [
        dist_th_window_worker(
            args,
            iR,
            iC,
            Iwin,
            lcwin,
            sigma2,
            ENL,
            binW,
            thProbs,
            Iu_global,
            meanTransact_global,
        )
        for iR, iC, Iwin, lcwin in windows
    ]


@tim
def dist_th(args, ds):
    """
    Optimized Python replacement of MATLAB dist_th:
      - normalize block outputs to process windows
      - precompute thProbs / Iu / meanTransact once
      - read row stripes from dask arrays once per stripe
      - slice windows from local numpy stripe instead of per-window .compute()

    Outputs stored into ds:
      ds.matThProb: (nR, nC, nCats)
      ds.matCat:    (nR, nC, nCats) bool
      ds.matThI_low:(nR, nC)
    """
    print("[dist_th] packing SBA windows and dispatching tasks...")

    # --- normalize get_block outputs to 1D (process col=1) ---
    args.r0 = _block_col(args.r0, 1).astype(np.int64, copy=False)
    args.nRows = _block_col(args.nRows, 1).astype(np.int64, copy=False)
    args.c0 = _block_col(args.c0, 1).astype(np.int64, copy=False)
    args.nCols = _block_col(args.nCols, 1).astype(np.int64, copy=False)

    nR = int(args.nR)
    nC = int(args.nC)
    total = nR * nC

    print(f"[dist_th] grid: nR={nR}, nC={nC}, total_windows={total}", flush=True)

    # --- class stats from optimizeDist6 ---
    sigma2 = np.asarray(ds.sigma2, dtype=float).reshape(-1)
    ENL = np.asarray(ds.n_est, dtype=float).reshape(-1)
    binW = np.asarray(ds.binWidth, dtype=float).reshape(-1)
    nCats = int(sigma2.size)

    print(
        f"[dist_th] class stats: nCats={nCats}, "
        f"sigma2.shape={sigma2.shape}, ENL.shape={ENL.shape}, binW.shape={binW.shape}",
        flush=True
    )

    # --- precompute thProbs / Iu / meanTransact once ---
    thProbs = np.arange(0.60, 0.9900001, 0.02, dtype=float)
    Iu_global, meanTransact_global, _ = build_Iu_and_meanTransact(thProbs, ENL, sigma2)

    print(
        f"[dist_th] precomputed threshold tables: "
        f"thProbs.shape={thProbs.shape}, "
        f"Iu.shape={np.asarray(Iu_global).shape}, "
        f"meanTransact.shape={np.asarray(meanTransact_global).shape}",
        flush=True
    )

    # --- persist source arrays once ---
    print("[dist_th] persisting arrays...", flush=True)
    ds.img_lp = ds.img_lp.persist()
    if hasattr(ds, "land_cover"):
        ds.land_cover = ds.land_cover.persist()
    print("[dist_th] persist done", flush=True)

    # --- allocate outputs ---

    matThProb = np.zeros((nR, nC, nCats), dtype=np.float32)
    matCat = np.zeros((nR, nC, nCats), dtype=bool)
    matThI_low = np.zeros((nR, nC), dtype=np.float32)
    matStatus = np.zeros((nR, nC), dtype=bool)

    # --- batching ---
    batch_size = max(1, int(getattr(args, "distThBatchSize", 600)))
    windows_per_task = max(1, int(getattr(args, "distThWindowsPerTask", 20)))
    row_batch_size = max(1, batch_size // max(1, nC))

    print(
        f"[dist_th] batch_size={batch_size}, "
        f"row_batch_size={row_batch_size}, "
        f"windows_per_task={windows_per_task}",
        flush=True
    )

    c0_all = np.asarray(args.c0, dtype=np.int64).reshape(-1)
    nCols_all = np.asarray(args.nCols, dtype=np.int64).reshape(-1)
    c_min_global = int(c0_all.min())
    c_max_global = int((c0_all + nCols_all).max())

    processed = 0

    for r_start in range(0, nR, row_batch_size):
        r_end = min(r_start + row_batch_size, nR)

        r0_batch = np.asarray(args.r0[r_start:r_end], dtype=np.int64).reshape(-1)
        nRows_batch = np.asarray(args.nRows[r_start:r_end], dtype=np.int64).reshape(-1)

        r_min = int(r0_batch.min())
        r_max = int((r0_batch + nRows_batch).max())

        # print(
        #     f"[dist_th] building row-batch rows {r_start}:{r_end} "
        #     f"(windows {(r_end-r_start)*nC}) "
        #     f"bbox=r[{r_min}:{r_max}], c[{c_min_global}:{c_max_global}]",
        #     flush=True
        # )

        # --- one compute per stripe ---
        if hasattr(ds, "land_cover"):
            Istripe, LCstripe = dask.compute(
                ds.img_lp[r_min:r_max, c_min_global:c_max_global],
                ds.land_cover[r_min:r_max, c_min_global:c_max_global],
            )
        else:
            Istripe = ds.img_lp[r_min:r_max, c_min_global:c_max_global].compute()
            LCstripe = None

        Istripe = np.asarray(Istripe, dtype=np.float64)
        if LCstripe is not None:
            LCstripe = np.asarray(LCstripe)

        # --- group adjacent windows into coarser Dask tasks ---
        tasks = []
        window_batch = []

        for iR in range(r_start, r_end):
            rr0 = int(args.r0[iR])
            rrn = int(args.nRows[iR])

            rr0_rel = rr0 - r_min
            row_I = Istripe[rr0_rel:rr0_rel + rrn, :]
            row_LC = LCstripe[rr0_rel:rr0_rel + rrn, :] if LCstripe is not None else None

            for iC in range(nC):
                cc0 = int(args.c0[iC])
                ccn = int(args.nCols[iC])

                cc0_rel = cc0 - c_min_global

                Iwin = row_I[:, cc0_rel:cc0_rel + ccn]
                lcwin = row_LC[:, cc0_rel:cc0_rel + ccn] if row_LC is not None else None

                window_batch.append((iR, iC, Iwin, lcwin))
                if len(window_batch) >= windows_per_task:
                    tasks.append(
                        dask.delayed(dist_th_window_batch_worker)(
                            args,
                            window_batch,
                            sigma2,
                            ENL,
                            binW,
                            thProbs,
                            Iu_global,
                            meanTransact_global,
                        )
                    )
                    window_batch = []

        if window_batch:
            tasks.append(
                dask.delayed(dist_th_window_batch_worker)(
                    args,
                    window_batch,
                    sigma2,
                    ENL,
                    binW,
                    thProbs,
                    Iu_global,
                    meanTransact_global,
                )
            )

        # print(f"[dist_th] submitting row-batch rows {r_start}:{r_end}", flush=True)
        batch_groups = dask.compute(*tasks)
        # print(f"[dist_th] row-batch rows {r_start}:{r_end} done", flush=True)

        # --- collect results ---
        for group in batch_groups:
            for item in group:
                if item is None:
                    continue

                iR, iC, thProbOpt, catOpt, thI_low = item
                iR = int(iR)
                iC = int(iC)

                thProbOpt = np.asarray(thProbOpt, dtype=np.float32).reshape(-1)
                catOpt = np.asarray(catOpt, dtype=bool).reshape(-1)

                if thProbOpt.size != nCats:
                    tmp = np.zeros((nCats,), dtype=np.float32)
                    tmp[: min(nCats, thProbOpt.size)] = thProbOpt[: min(nCats, thProbOpt.size)]
                    thProbOpt = tmp

                if catOpt.size != nCats:
                    tmpb = np.zeros((nCats,), dtype=bool)
                    tmpb[: min(nCats, catOpt.size)] = catOpt[: min(nCats, catOpt.size)]
                    catOpt = tmpb

                matThProb[iR, iC, :] = thProbOpt
                matCat[iR, iC, :] = catOpt
                matThI_low[iR, iC] = np.float32(thI_low)
                matStatus[iR, iC] = True

        processed += (r_end - r_start) * nC
        if (processed % 5000 == 0) or (processed == total):
            print(
                f"[dist_th] progress: {processed}/{total} windows "
                f"({processed / total * 100:.1f}%)",
                flush=True
            )

    ds.matThProb = matThProb
    ds.matCat = matCat
    ds.matThI_low = matThI_low
    ds.matStatus = matStatus

    print("[dist_th] window-wise thresholding done.", flush=True)
    print("[dist_th] entering dist_th_postprocess...", flush=True)

    args, ds = dist_th_postprocess(args, ds)

    print("[dist_th] dist_th_postprocess finished", flush=True)
    print("[dist_th] done", flush=True)

    return args, ds


def Binary_classification(args, ds):
    with Timer('BC TIME ' + args.filepath[0]):
        rowsImage, colsImage = ds.img_lp.shape

        # -------------------------------------------------
        # Part 1) SBA windows for optimizeDist6
        # -------------------------------------------------
        args.blockSizeSBA = max(int(round(rowsImage / 50)), int(round(colsImage / 50)))

        nR, nC, r0, c0, nRows, nCols, rowsImage, colsImage = get_block(
            rowsImage, colsImage,
            block_size=args.blockSizeSBA,
            overlap=int(round(args.blockSizeSBA * args.overlapRatio / 2)),
            offset=False,
            keep_size=True
        )

        args.nR, args.nC = nR, nC
        args.r0, args.c0 = r0, c0
        args.nRows, args.nCols = nRows, nCols

        print(
            f"[Binary_classification] optimizeDist6 grid: "
            f"blockSizeSBA={args.blockSizeSBA}, "
            f"overlap={int(round(args.blockSizeSBA * args.overlapRatio / 2))}, "
            f"nR={args.nR}, nC={args.nC}",
            flush=True
        )

        # optimizeDist6 uses SBA windows
        args, ds = optimizeDist6(args, ds)
        if os.environ.get("RAPID_STOP_AFTER_SAMPLE") == "1":
            print("[Binary_classification] RAPID_STOP_AFTER_SAMPLE=1: stop after initial samples", flush=True)
            return args, ds

        # -------------------------------------------------
        # Part 2) dist_th windows
        # -------------------------------------------------
        args.SBAWinSize = int(getattr(args, "SBAWinSize", 100))

        dist_block_size = max(1, int(round(args.SBAWinSize / 2.0)))
        dist_overlap = max(0, int(round(args.SBAWinSize / 4.0)))

        nR, nC, r0, c0, nRows, nCols, _, _ = get_block(
            rowsImage, colsImage,
            block_size=dist_block_size,
            overlap=dist_overlap,
            offset=False,
            keep_size=True
        )

        args.nR, args.nC = nR, nC
        args.r0, args.c0 = r0, c0
        args.nRows, args.nCols = nRows, nCols

        print(
            f"[Binary_classification] dist_th grid: "
            f"SBAWinSize={args.SBAWinSize}, "
            f"block_size={dist_block_size}, "
            f"overlap={dist_overlap}, "
            f"nR={args.nR}, nC={args.nC}",
            flush=True
        )

        args, ds = dist_th(args, ds)

        if bool(args.tempfiles):
            for itemp in args.tempfiles:
                print('closing ' + itemp.name)
                itemp.close()

    return args, ds
