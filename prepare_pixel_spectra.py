#!/usr/bin/env python3
"""Per-pixel Stokes spectra for RM-Tools QU-fitting, from a set of single-frequency images.

Runs the three steps in order on every image matched by --images:

  1. rms     PyBDSF Stokes I rms map with an optimised rms_box     (rms_map.py)
  2. extract one table of usable pixels per frequency              (qu_fit_prep.py)
  3. spectra one headerless pixel_<p>.txt per pixel, all freqs     (transpose_freq_pixels.py)

The images must share one pixel grid and one restoring beam (smooth them to a common
resolution first). Output layout under --outdir:

  rms_maps/        image_rms_map_<freq>_Hz.fits, rms_box_search_<freq>_Hz.txt
  per_frequency/   pixels_<freq>_Hz.txt
  pixel_files/     pixel_<p>.txt          <- input for `qufit`
  pixel_index.txt  p, x, y, RA, Dec, mean Stokes I of every pixel in pixel_files/
  frequencies.txt  the frequencies used (Hz)

Examples
  python prepare_pixel_spectra.py --images "FITS_files/*.fits" --outdir qufit_input
  python prepare_pixel_spectra.py --images "FITS_files/*.fits" --steps extract spectra   # reuse rms maps
  python prepare_pixel_spectra.py --images "FITS_files/*.fits" --write-sbatch job.sbatch --account <acc>
"""
import argparse
import glob
import os
import shlex
import sys
import time

import numpy as np

STEPS = ("rms", "extract", "spectra")


def log(msg):
    print(msg, flush=True)


def write_sbatch(path, a, argv):
    """SLURM job that re-runs this exact command (minus --write-sbatch)."""
    args, skip = [], False
    for x in argv[1:]:
        if skip:
            skip = False
            continue
        if x == "--write-sbatch":
            skip = True
            continue
        args.append(x)
    here = os.path.dirname(os.path.abspath(__file__))
    lines = ["#!/bin/bash", "#SBATCH --job-name=pixel_spectra", f"#SBATCH --time={a.time}",
             f"#SBATCH --mem={a.mem}", "#SBATCH --cpus-per-task=1",
             "#SBATCH --output=pixel_spectra-%j.out"]
    if a.account:
        lines.append(f"#SBATCH --account={a.account}")
    if a.partition:
        lines.append(f"#SBATCH --partition={a.partition}")
    if a.env:
        lines.append(f"source {shlex.quote(a.env)}")
    lines += [f"cd {shlex.quote(os.getcwd())}",
              "python " + shlex.quote(os.path.join(here, "prepare_pixel_spectra.py")) + " "
              + " ".join(shlex.quote(x) for x in args)]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"wrote {path}  (submit with: sbatch {path})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, nargs="+",
                   help="single-frequency full-Stokes FITS images (paths or quoted glob patterns)")
    p.add_argument("--outdir", default="qufit_input")
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    p.add_argument("--nsigma", type=float, default=5.0, help="errors = nsigma x local rms [5]")
    p.add_argument("--initial-box", type=int, default=83, help="starting PyBDSF rms_box, pixels [83]")
    p.add_argument("--tolerance", type=float, default=0.1, help="target |mean-median|/median of the rms map [0.1]")
    p.add_argument("--max-iters", type=int, default=50)
    p.add_argument("--header", action="store_true", help="keep a column-name line in pixel_<p>.txt")
    g = p.add_argument_group("SLURM (only with --write-sbatch)")
    g.add_argument("--write-sbatch", metavar="FILE", help="write a SLURM job running this command instead of running it")
    g.add_argument("--account", default="")
    g.add_argument("--partition", default="")
    g.add_argument("--time", default="12:00:00")
    g.add_argument("--mem", default="64G")
    g.add_argument("--env", default="", help="script to `source` first, e.g. a venv's bin/activate")
    a = p.parse_args()

    if a.write_sbatch:
        write_sbatch(a.write_sbatch, a, sys.argv)
        return

    images = sorted({f for pat in a.images for f in (glob.glob(pat) or [pat])})
    missing = [f for f in images if not os.path.exists(f)]
    if missing:
        sys.exit("ERROR: not found: " + ", ".join(missing))
    log(f"{len(images)} images")

    from astropy.io import fits
    from fits_utils import freq_tag, get_freq, read_stokes_planes
    from rms_map import optimise_rms_box
    from qu_fit_prep import extract_pixels
    from transpose_freq_pixels import transpose

    rms_dir = os.path.join(a.outdir, "rms_maps")
    tab_dir = os.path.join(a.outdir, "per_frequency")
    pix_dir = os.path.join(a.outdir, "pixel_files")
    t0 = time.time()

    shape = None
    for k, img in enumerate(images, 1):
        freq = get_freq(fits.getheader(img))
        log(f"[{k}/{len(images)}] {os.path.basename(img)}  ({freq / 1e6:.3f} MHz)")
        hdr = fits.getheader(img)
        this_shape = (hdr["NAXIS2"], hdr["NAXIS1"])
        if shape is None:
            shape = this_shape
        elif this_shape != shape:
            sys.exit(f"ERROR: {img} is {this_shape}, the first image is {shape}; regrid to one grid first")
        rms_file = os.path.join(rms_dir, f"image_rms_map_{freq_tag(freq)}_Hz.fits")
        if "rms" in a.steps:
            rms_file = optimise_rms_box(img, rms_dir, a.initial_box, a.tolerance, a.max_iters, log=log)
        if "extract" in a.steps:
            if not os.path.exists(rms_file):
                sys.exit(f"ERROR: {rms_file} missing; run the rms step first")
            extract_pixels(img, rms_file, tab_dir, a.nsigma, log=log)

    if "spectra" in a.steps:
        log("assembling per-pixel spectra")
        common, freqs = transpose(tab_dir, pix_dir, a.header, log=log)
        np.savetxt(os.path.join(a.outdir, "frequencies.txt"), freqs, fmt="%.6f", header="freq(Hz)")
        planes, _, wcs = read_stokes_planes(images[0])
        ny, nx = planes["I"].shape
        y, x = np.divmod(common, nx)
        ra, dec = wcs.pixel_to_world_values(x, y)
        stack = []
        for f in sorted(glob.glob(os.path.join(tab_dir, "pixels_*_Hz.txt"))):
            t = np.loadtxt(f, skiprows=1, ndmin=2)
            ids = t[:, 0].astype(np.int64)
            srt = np.argsort(ids)
            stack.append(t[srt[np.searchsorted(ids[srt], common)], 1])
        meanI = np.mean(stack, axis=0)
        np.savetxt(os.path.join(a.outdir, "pixel_index.txt"),
                   np.column_stack([common, x, y, ra, dec, meanI]),
                   fmt="%d %d %d %.7f %.7f %.6e",
                   header="p x y RA(deg) Dec(deg) mean_I(mJy/beam)   [p = y*nx + x, 0-based]")
        log(f"wrote {os.path.join(a.outdir, 'pixel_index.txt')}")
    log(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
