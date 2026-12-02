#!/usr/bin/env python3
"""Step 3: turn the per-frequency tables into one spectrum file per pixel.

Reads every pixels_<freq>_Hz.txt from step 2 and keeps only the pixels present at every
frequency. Each kept pixel p gets pixel_<p>.txt with one row per frequency (ascending),

    freq(Hz)  I  Q  U  sigma_I  sigma_Q  sigma_U       (mJy/beam)

written without a header line, which is the plain ASCII table that the RM-Tools
QU-fitting module (qufit) reads.

    python transpose_freq_pixels.py per_frequency --outdir pixel_files
"""
import argparse
import glob
import os
import re

import numpy as np

PAT = re.compile(r"pixels_(.+)_Hz\.txt$")
COLS = "freq(Hz) I(mJy/beam) Q(mJy/beam) U(mJy/beam) err_I(mJy/beam) err_Q(mJy/beam) err_U(mJy/beam)"


def transpose(indir, outdir, write_header=False, log=print):
    files = [f for f in glob.glob(os.path.join(indir, "pixels_*_Hz.txt")) if PAT.search(f)]
    if not files:
        raise FileNotFoundError(f"no pixels_<freq>_Hz.txt files in {indir}")
    freqs = np.array([float(PAT.search(f).group(1)) for f in files])
    order = np.argsort(freqs)
    files, freqs = [files[i] for i in order], freqs[order]

    tables = [np.loadtxt(f, skiprows=1, ndmin=2) for f in files]
    common = tables[0][:, 0].astype(np.int64)
    for t in tables[1:]:
        common = np.intersect1d(common, t[:, 0].astype(np.int64), assume_unique=True)
    log(f"  {len(files)} frequencies; {common.size} pixels present at all of them")

    # (n_freq, n_pixel, 6) block of I, Q, U and errors for the common pixels
    block = np.empty((len(files), common.size, 6))
    for k, t in enumerate(tables):
        ids = t[:, 0].astype(np.int64)
        srt = np.argsort(ids)
        block[k] = t[srt[np.searchsorted(ids[srt], common)], 1:]

    os.makedirs(outdir, exist_ok=True)
    hdr = COLS + "\n" if write_header else ""
    for j, pix in enumerate(common):
        rows = np.column_stack([freqs, block[:, j, :]])
        with open(os.path.join(outdir, f"pixel_{pix}.txt"), "w") as f:
            f.write(hdr)
            np.savetxt(f, rows, fmt="%.10e %.6e %.6e %.6e %.6e %.6e %.6e")
    log(f"  wrote {common.size} pixel spectra to {outdir}/")
    return common, freqs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("indir", help="folder holding the pixels_<freq>_Hz.txt files")
    p.add_argument("--outdir", default="pixel_files")
    p.add_argument("--header", action="store_true", help="keep a column-name line (qufit expects none)")
    a = p.parse_args()
    transpose(a.indir, a.outdir, a.header)


if __name__ == "__main__":
    main()
