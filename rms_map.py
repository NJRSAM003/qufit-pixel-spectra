#!/usr/bin/env python3
"""Step 1: a spatially varying Stokes I rms map for one single-frequency image.

PyBDSF estimates the rms in a sliding box of width r pixels (rms_box). Too small a box
follows the sources, too large a box misses real noise variations. The box is chosen
iteratively, judged by how far the mean of the rms map sits from its median,

    Delta_frac = |mean(rms) - median(rms)| / median(rms)

The search stops when Delta_frac <= tolerance (default 0.1) or when Delta_frac stops
improving (a turning point); the best box found is then used for the final map, written
as image_rms_map_<freq>_Hz.fits.

    python rms_map.py image.fits --outdir rms_maps
"""
import argparse
import os
import shutil
import tempfile

import numpy as np

from fits_utils import freq_tag, get_freq, read_2d


def _import_bdsf():
    """PyBDSF calls multiprocessing.set_start_method('fork') on import, which raises if the
    start method was already fixed by an earlier import; allow it to override in that case."""
    try:
        import bdsf
    except RuntimeError as err:
        if "context has already been set" not in str(err):
            raise
        import multiprocessing
        _orig = multiprocessing.set_start_method
        multiprocessing.set_start_method = lambda method, force=True: _orig(method, force=True)
        try:
            import bdsf
        finally:
            multiprocessing.set_start_method = _orig
    return bdsf


def _pybdsf_rms(image, box, outfile):
    bdsf = _import_bdsf()
    img = bdsf.process_image(image, rms_box=(box, box), rms_map=True, atrous_do=False, quiet=True)
    img.export_image(outfile=outfile, img_type="rms", img_format="fits", clobber=True)


def frac_diff(rms):
    rms = rms[np.isfinite(rms)]
    mean, med = float(np.mean(rms)), float(np.median(rms))
    return abs(mean - med) / med, mean / med


def optimise_rms_box(image, outdir, initial_box=83, tolerance=0.1, max_iters=50,
                     min_box=10, stall=0.005, log=print):
    """Search rms_box for `image`, write the final rms map into `outdir`, return its path."""
    from astropy.io import fits
    freq = get_freq(fits.getheader(image))
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"image_rms_map_{freq_tag(freq)}_Hz.fits")
    tmpdir = tempfile.mkdtemp(prefix="rmsbox_")
    trials = []                                   # (box, frac, ratio)
    box, best_box, best_frac, prev = int(initial_box), int(initial_box), np.inf, None
    try:
        for it in range(1, max_iters + 1):
            tmp = os.path.join(tmpdir, f"rms_{box}.fits")
            _pybdsf_rms(image, box, tmp)
            frac, ratio = frac_diff(read_2d(tmp))
            trials.append((box, frac, ratio))
            log(f"  iteration {it}: rms_box = {box:4d} px, Delta_frac = {frac:.4f}")
            if frac < best_frac:
                best_frac, best_box = frac, box
            if frac <= tolerance:
                log(f"  Delta_frac <= {tolerance}: converged")
                break
            if prev is not None and (frac > prev or prev - frac < stall):
                log("  Delta_frac no longer improving: turning point reached")
                break
            prev = frac
            # grow the box when the map is dominated by low values, shrink it when sources
            # inflate the mean, otherwise step up gently
            new = int(box * 1.5) if ratio < 0.95 else max(min_box, int(box * 0.7)) if ratio > 1.05 else int(box * 1.1)
            if new in [t[0] for t in trials]:
                log("  next box already tried: stopping")
                break
            box = new
        shutil.copyfile(os.path.join(tmpdir, f"rms_{best_box}.fits"), out)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    with open(os.path.join(outdir, f"rms_box_search_{freq_tag(freq)}_Hz.txt"), "w") as f:
        f.write(f"# image: {image}\n# chosen rms_box = {best_box} px, Delta_frac = {best_frac:.4f}\n")
        f.write("# rms_box_px  Delta_frac  mean/median\n")
        for b, fr, ra in trials:
            f.write(f"{b:6d}  {fr:.5f}  {ra:.5f}\n")
    log(f"  chosen rms_box = {best_box} px (Delta_frac = {best_frac:.4f}) -> {out}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", help="single-frequency, full-Stokes FITS image")
    p.add_argument("--outdir", default="rms_maps")
    p.add_argument("--initial-box", type=int, default=83, help="starting rms_box in pixels [83]")
    p.add_argument("--tolerance", type=float, default=0.1, help="target Delta_frac [0.1]")
    p.add_argument("--max-iters", type=int, default=50)
    a = p.parse_args()
    optimise_rms_box(a.image, a.outdir, a.initial_box, a.tolerance, a.max_iters)


if __name__ == "__main__":
    main()
