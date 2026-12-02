"""Small helpers shared by the pipeline steps: reading a full-Stokes, single-frequency
FITS image and its reference frequency."""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def get_freq(header):
    """Reference frequency of a single-frequency image, in Hz.

    Looks for a FREQ keyword first, then for a frequency axis among axes 3 and 4."""
    if "FREQ" in header:
        return float(header["FREQ"])
    for ax in (3, 4):
        ctype = str(header.get(f"CTYPE{ax}", "")).upper()
        cunit = str(header.get(f"CUNIT{ax}", "")).strip().lower()
        if ctype.startswith("FREQ") or cunit in ("hz", "khz", "mhz", "ghz"):
            scale = {"khz": 1e3, "mhz": 1e6, "ghz": 1e9}.get(cunit, 1.0)
            return float(header[f"CRVAL{ax}"]) * scale
    raise ValueError("No frequency found in the header (FREQ keyword or a FREQ axis 3/4).")


def stokes_axis_order(header, ndim):
    """Index (in the numpy data array) of the Stokes axis, or None."""
    for ax in range(1, ndim + 1):
        if str(header.get(f"CTYPE{ax}", "")).upper().startswith("STOKES"):
            return ndim - ax          # FITS axis n is numpy axis ndim - n
    return None


def read_stokes_planes(path):
    """Return ({'I','Q','U'(,'V')}: 2D arrays in Jy/beam), header, 2D celestial WCS.

    Accepts the usual layouts of single-frequency full-Stokes images:
    (Stokes, freq, y, x), (freq, Stokes, y, x) and (Stokes, y, x)."""
    with fits.open(path) as hdul:
        data = np.asarray(hdul[0].data, dtype=float)
        header = hdul[0].header
    sax = stokes_axis_order(header, data.ndim)
    if sax is None:
        raise ValueError(f"{path}: no STOKES axis in the header")
    data = np.moveaxis(data, sax, 0)                 # Stokes first
    data = data.reshape(data.shape[0], -1, data.shape[-2], data.shape[-1])[:, 0]
    if data.shape[0] < 3:
        raise ValueError(f"{path}: needs at least Stokes I, Q and U (found {data.shape[0]} planes)")
    planes = {s: data[i] for i, s in enumerate("IQUV"[: data.shape[0]])}
    return planes, header, WCS(header).celestial


def read_2d(path):
    """First 2D plane of a FITS image (e.g. a PyBDSF rms map)."""
    with fits.open(path) as hdul:
        d = np.asarray(hdul[0].data, dtype=float)
    return d.reshape(-1, d.shape[-2], d.shape[-1])[0]


def freq_tag(freq_hz):
    """Frequency string used in every per-frequency file name."""
    return f"{freq_hz:.4f}".rstrip("0").rstrip(".")
