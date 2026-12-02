# qufit-pixel-spectra

> **Per-pixel Stokes spectra for QU-fitting**: turn a set of single-frequency, full-Stokes radio images into one spectrum file per pixel, ready for the RM-Tools `qufit` module.

## What it does

The input is a set of single-frequency full-Stokes images (I, Q, U[, V]), for example the multi-frequency synthesis (MFS) image of each spectral window. They must share one pixel grid and one restoring beam, so smooth them to a common resolution first.

| Step | Script | What happens |
|---|---|---|
| `rms` | [`rms_map.py`](rms_map.py) | PyBDSF Stokes I rms map for each image. The rms box width is searched iteratively until the mean and median of the rms map agree to within a tolerance, Δ = \|mean − median\| / median ≤ 0.1 by default, or until Δ stops improving. Written as `image_rms_map_<freq>_Hz.fits`. |
| `extract` | [`qu_fit_prep.py`](qu_fit_prep.py) | For each image, one row per usable pixel: `p, I, Q, U, σ_I, σ_Q, σ_U` in mJy/beam, with σ = n_σ × local rms (n_σ = 5 by default). Blank pixels and pixels with Stokes I ≤ 0 are skipped. Written as `pixels_<freq>_Hz.txt`. |
| `spectra` | [`transpose_freq_pixels.py`](transpose_freq_pixels.py) | Keeps the pixels present at every frequency and writes `pixel_<p>.txt` with one row per frequency, `freq(Hz) I Q U σ_I σ_Q σ_U`, with no header line. This is the format `qufit` reads. |

The pixel index `p` is the flattened position in the image, `p = y·nx + x`, 0-based. The file `pixel_index.txt` maps every `p` to `x, y, RA, Dec` and its mean Stokes I, so a pixel can be found by position or sorted by brightness.

PyBDSF maps only the Stokes I rms, so the same local rms is used as the error on Q and U.

## Quick start

```bash
git clone https://github.com/NJRSAM003/qufit-pixel-spectra.git
cd qufit-pixel-spectra
pip install -r requirements.txt          # PyBDSF is easiest from conda-forge: conda install -c conda-forge bdsf

python prepare_pixel_spectra.py --images "/path/to/images/*.fits" --outdir qufit_input
```

Then fit any pixel with RM-Tools:

```bash
sort -k6 -g -r qufit_input/pixel_index.txt | head      # brightest pixels in Stokes I
qufit qufit_input/pixel_files/pixel_<p>.txt -m 1     # model 1, see `qufit -h` for the others
```

### Options

```bash
python prepare_pixel_spectra.py -h
  --steps rms extract spectra     run only some steps (e.g. reuse rms maps: --steps extract spectra)
  --nsigma 5                      errors = nsigma x local rms
  --initial-box 83                starting PyBDSF rms_box (pixels)
  --tolerance 0.1                 target |mean - median| / median of the rms map
  --header                        keep a column-name line in pixel_<p>.txt
```

Each step also runs on its own (`python rms_map.py -h`, `python qu_fit_prep.py -h`, `python transpose_freq_pixels.py -h`).

### On a SLURM cluster

```bash
python prepare_pixel_spectra.py --images "/path/to/images/*.fits" --outdir qufit_input \
    --write-sbatch pixel_spectra.sbatch --account <account> --env ~/venvs/<venv>/bin/activate --mem 128G
sbatch pixel_spectra.sbatch
```

## Outputs

```
<outdir>/
├── rms_maps/          image_rms_map_<freq>_Hz.fits, rms_box_search_<freq>_Hz.txt (every box tried)
├── per_frequency/     pixels_<freq>_Hz.txt
├── pixel_files/       pixel_<p>.txt          <- qufit input
├── pixel_index.txt    p, x, y, RA, Dec, mean Stokes I
└── frequencies.txt    frequencies used (Hz)
```

A large image produces one file per pixel (millions for a full field), so crop the images to the region of interest first if only part of the field is needed.

## Requirements

Python ≥ 3.8 with `numpy`, `astropy` and `bdsf` (PyBDSF); see [`requirements.txt`](requirements.txt). RM-Tools is only needed for the fitting itself.

## Credits

- **[RM-Tools](https://github.com/CIRADA-Tools/RM-Tools)** (CIRADA): the QU-fitting module these files are prepared for.
- **[PyBDSF](https://github.com/lofar-astron/PyBDSF)**: the rms maps.
