#!/usr/bin/env python3
"""Step 2: one table of every usable pixel for one single-frequency image.

Reads Stokes I, Q, U (Jy/beam) and the rms map from step 1, converts to mJy/beam and
writes pixels_<freq>_Hz.txt with one row per pixel,

    p  I  Q  U  sigma_I  sigma_Q  sigma_U        (mJy/beam)

where p is the flattened pixel index (p = y * nx + x, 0-based) and

    sigma_X,p = n_sigma * rms_p * 1e3            for X in {I, Q, U}

PyBDSF only maps the Stokes I rms, so the same local rms is used for Q and U. Pixels that
are blank (NaN) or have Stokes I <= 0 are skipped.

    python qu_fit_prep.py image.fits rms_maps/image_rms_map_<freq>_Hz.fits --nsigma 5
"""
import argparse
import os

import numpy as np

from fits_utils import freq_tag, get_freq, read_2d, read_stokes_planes

HEADER = ("pixel_number  I(mJy/beam)  Q(mJy/beam)  U(mJy/beam)  "
          "err_I(mJy/beam)  err_Q(mJy/beam)  err_U(mJy/beam)")


def extract_pixels(image, rms_map, outdir, nsigma=5.0, log=print):
    planes, header, _ = read_stokes_planes(image)
    freq = get_freq(header)
    rms = read_2d(rms_map)
    I, Q, U = planes["I"], planes["Q"], planes["U"]
    if rms.shape != I.shape:
        raise ValueError(f"rms map {rms.shape} and image {I.shape} differ in shape")
    good = np.isfinite(I) & (I > 0) & np.isfinite(Q) & np.isfinite(U) & np.isfinite(rms)
    p = np.flatnonzero(good)
    err = nsigma * rms.ravel()[p] * 1e3
    rows = np.column_stack([p, I.ravel()[p] * 1e3, Q.ravel()[p] * 1e3, U.ravel()[p] * 1e3, err, err, err])
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"pixels_{freq_tag(freq)}_Hz.txt")
    np.savetxt(out, rows, fmt="%-12d %.6e %.6e %.6e %.6e %.6e %.6e", header=HEADER, comments="")
    log(f"  {p.size} of {I.size} pixels kept -> {out}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", help="single-frequency, full-Stokes FITS image")
    p.add_argument("rms_map", help="rms map from rms_map.py")
    p.add_argument("--outdir", default="per_frequency")
    p.add_argument("--nsigma", type=float, default=5.0, help="factor applied to the rms to give the errors [5]")
    a = p.parse_args()
    extract_pixels(a.image, a.rms_map, a.outdir, a.nsigma)


if __name__ == "__main__":
    main()
