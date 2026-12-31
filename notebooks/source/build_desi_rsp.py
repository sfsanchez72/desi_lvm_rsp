# %% [markdown]
# # Construction of the DESI stellar templates
#
# This notebook builds the resolved stellar population (RSP) templates of the LVM Data Analysis Pipeline (LVM-DAP) from the public
# [library of 22,255 DESI stars](https://doi.org/10.5281/zenodo.25758539), and compares the result with the published
# [templates, version 57](https://doi.org/10.5281/zenodo.25768488). It uses the functions of the package `desi_lvm_rsp`, the same as the
# script `scripts/build_two_stage.py`, which wrote the published files.
#
# The steps are:
#
# 1. the stars and their parameters;
# 2. the spectra: normalization and spectral resolution;
# 3. first stage: average of the stars in each bin of parameters;
# 4. second stage: groups of similar spectra, whose averages are the templates;
# 5. the distribution of the stellar parameters in each template.
#
# The selection of the stars from the DESI catalogue is not repeated here. It is described in the article (Sánchez, in preparation), and done
# by the scripts listed in the `README.md` of the repository.

# %% [markdown]
# ## 1. Files and options
#
# Download from Zenodo the files `desi_rsp_d57_stars.fits` and `desi_rsp_d57_rest_*.fits` (4.8 GB) of the library, and
# `desi-d57ts-obs-cl-*.fits` of the templates. Give their directories with the environment variables `DESI_RSP_INPUT` and
# `DESI_RSP_TEMPLATES`, or put them in `data/input_library` and `data/templates`.
#
# `N_TEMPLATES` is the number of templates: 4, 12, 36, 108 or 342 in the published files. The notebook needs about 4 GB of memory.

# %%
import os
import sys
import warnings
from pathlib import Path

for _name in ("OMP", "OPENBLAS", "MKL"):
    os.environ[f"{_name}_NUM_THREADS"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from matplotlib.colors import LogNorm, PowerNorm

ROOT = Path.cwd() if (Path.cwd() / "src/desi_lvm_rsp").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import binning, figstyle, library

INPUT = Path(os.environ.get("DESI_RSP_INPUT", ROOT / "data/input_library"))
TEMPLATES = Path(os.environ.get("DESI_RSP_TEMPLATES", ROOT / "data/templates"))
N_TEMPLATES = 36
SEED = 42
warnings.filterwarnings("ignore", "All-NaN slice")                  # pixels without valid values
warnings.filterwarnings("ignore", "Graph is not fully connected")   # see Section 5

figstyle.apply(20)
plt.rcParams.update({"figure.dpi": 55, "xtick.labelsize": 19, "ytick.labelsize": 19, "legend.fontsize": 19, "legend.frameon": False,
                     "axes.linewidth": 1.4, "figure.constrained_layout.use": True, "image.cmap": "plasma"})
LABEL = {"TEFF": r"log ($T_{\rm eff}$/K)", "LOGG": r"log $g$", "MET": "[Fe/H]", "ALPHAM": r"[$\alpha$/Fe]"}

# %% [markdown]
# ## 2. The stars
#
# Each star has an adopted temperature, gravity, [Fe/H] and [$\alpha$/Fe], from one of the two DESI pipelines (RVS or SP). `REGIME` gives the
# type: `cool`, or hot with parameters of RVS or SP. At most ten stars are kept in each bin of the four parameters, those of highest S/N in the blue camera.
# Bins with only one or two stars are also used, one star at a time (`BIN_KEPT` is false).

# %%
stars = Table.read(INPUT / "desi_rsp_d57_stars.fits")
par = {"TEFF": np.log10(np.asarray(stars["FINAL_TEFF"], float)), "LOGG": np.asarray(stars["FINAL_LOGG"], float),
       "MET": np.asarray(stars["FINAL_FEH"], float), "ALPHAM": np.asarray(stars["FINAL_ALPHAFE"], float)}
kept = np.asarray(stars["BIN_KEPT"], bool)
print(len(stars), "stars;", {str(k): int(n) for k, n in zip(*np.unique(np.asarray(stars["REGIME"]).astype(str), return_counts=True))})
print(int(kept.sum()), "in bins with three or more candidates;", int((~kept).sum()), "in bins with one or two")
print("corrected for extinction:", int(np.isfinite(stars["A0_DERED"]).sum()))

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
for a, (x, y) in zip(ax, (("TEFF", "LOGG"), ("MET", "ALPHAM"))):
    h = a.hist2d(par[x], par[y], bins=70, cmap="plasma", norm=LogNorm())
    a.set(xlabel=LABEL[x], ylabel=LABEL[y])
    fig.colorbar(h[3], ax=a, label="stars")
ax[0].invert_xaxis(); ax[0].invert_yaxis()
plt.show()

# %% [markdown]
# ## 3. The spectra
#
# The files `rest` contain the spectra as they are averaged: in the rest frame, in air wavelengths, with steps of 0.5 Å, corrected for
# extinction and divided by the median flux between 5450 and 5550 Å. `VALID` is 1 for the pixels that can be used.
#
# The lower panel shows the instrumental resolution of these stars. The templates keep this resolution; the resolution of the LVM and the
# comparison between both are described in the article.

# %%
with fits.open(INPUT / "desi_rsp_d57_rest_000.fits") as h:
    head = h["FLUX"].header
    wave = head["CRVAL1"] + head["CDELT1"] * np.arange(head["NAXIS1"])
    first = np.flatnonzero(np.asarray(stars["FILE"]) == 0)
    pick = first[np.argsort(par["TEFF"][first])[np.linspace(0, len(first) - 1, 5).astype(int)]]
    rows = np.asarray(stars["ROW"])[pick]
    example = [np.where(h["VALID"].data[r] > 0, h["FLUX"].data[r], np.nan) for r in rows]
    lsf = np.nanpercentile(np.where(h["VALID"].data[:300] > 0, h["LSF_SIGMA"].data[:300], np.nan)[:, ::10], [16, 50, 84], axis=0)

fig, ax = plt.subplots(2, 1, figsize=(14, 10), sharex=True, height_ratios=(3, 1.3))
colors = plt.get_cmap("plasma")(np.linspace(0, 0.85, 5))
for i, (f, c) in enumerate(zip(example, colors)):
    ax[0].plot(wave, f / np.nanpercentile(f, 99) + 1.4 * i, color=c, lw=0.8)
    ax[0].text(9800, 1.4 * i + 1.07, f"{stars['FINAL_TEFF'][pick[i]]:.0f} K", ha="right", color=c)
ax[0].set(ylabel="flux + constant", xlim=(3600, 9824), ylim=(-0.1, 7), yticks=[])
ax[1].fill_between(wave[::10], lsf[0], lsf[2], color="0.8")
ax[1].plot(wave[::10], lsf[1], color=colors[0])
ax[1].set(xlabel=r"wavelength ($\rm\AA$)", ylabel=r"$\sigma$ ($\rm\AA$)")
plt.show()

# %% [markdown]
# ## 4. First stage: average of each bin
#
# The spectra of the stars in the same bin are averaged without weights, using in each pixel the stars with a valid value. A star of a bin with
# only one or two stars is an input by itself. In this way, a common type of star does not dominate the templates.

# %%
key = np.where(kept, np.asarray(stars["BIN_ID"], np.int64), -1 - np.arange(len(stars)))
_, start, code = np.unique(key, return_index=True, return_inverse=True)
rank = np.empty(len(start), int)
rank[np.argsort(start)] = np.arange(len(start))          # inputs in order of appearance, as in the script
star_input = rank[code]
n_input = len(start)

total, count = np.zeros((n_input, wave.size)), np.zeros((n_input, wave.size), np.int16)
for k in np.unique(stars["FILE"]):
    here = np.flatnonzero(np.asarray(stars["FILE"]) == k)
    with fits.open(INPUT / f"desi_rsp_d57_rest_{int(k):03d}.fits") as h:
        if not np.array_equal(h["STARS"].data["STAR_ID"][np.asarray(stars["ROW"])[here]], np.asarray(stars["STAR_ID"])[here]):
            raise ValueError(f"the rows of file {k} are not those of the star table")
        flux, valid = h["FLUX"].data, h["VALID"].data > 0
        for i, r in zip(here, np.asarray(stars["ROW"])[here]):
            v = valid[r]
            total[star_input[i], v] += flux[r, v]
            count[star_input[i]] += v
with np.errstate(invalid="ignore"):
    mean = (total / count).astype(np.float32)
del total
print(n_input, "inputs from", len(stars), "stars;", int((np.bincount(star_input) == 1).sum()), "of a single star")

# %% [markdown]
# ## 5. Second stage: the templates
#
# The inputs are divided into groups of similar spectra with the spectral clustering of `scikit-learn`, with three neighbours, as for the MaStar
# templates of Sánchez et al. (2025). Only the shape of the spectra is used, in the pixels valid in all the inputs; the stellar parameters are not used. Here the
# seed of the random numbers is fixed, so the groups are always the same.
#
# The graph of neighbours has 16 separate parts, the largest with 95% of the inputs; `scikit-learn` gives a warning about it, which is not shown.
#
# The template is the average of the inputs of the group. A few pixels without any valid spectrum, inside the telluric band at 7600 Å, are interpolated.

# %%
valid = count > 0
common = valid.all(0)
groups = library.cluster_spectra(mean[:, common].astype(np.float64), N_TEMPLATES, SEED)
spectra, scatter, n_valid = library.aggregate(mean.astype(float), valid, groups)
i0, i1, gaps = library.d46_range_and_gaps(n_valid)
spectra, scatter = (library.fill_gaps(x, gaps)[:, i0:i1 + 1] for x in (spectra, scatter))
wt = wave[i0:i1 + 1]
print(int(common.sum()), "pixels compared, between", wave[common][0], "and", wave[common][-1], "A")
print(len(spectra), "templates between", wt[0], "and", wt[-1], "A; inputs per template: median", int(np.median(np.bincount(groups))),
      "minimum", np.bincount(groups).min(), "maximum", np.bincount(groups).max())
print("interpolated pixels:", sum(b - a for _, a, b in gaps))

# %% [markdown]
# The parameters of an input are the averages of its stars, and those of a template the averages of its inputs.

# %%
inputs = binning.stage1_parameters({**par, "FNORM": np.asarray(stars["FNORM_OBS"], float)}, star_input)
template_par = library.mastar_parameters({k: np.asarray(v, np.float32 if k != "N_ST" else np.int64) for k, v in inputs.items()}, groups)

order = np.argsort(template_par["TEFF"])
show = order[np.linspace(0, len(order) - 1, 6).astype(int)]
fig, ax = plt.subplots(figsize=(14, 9))
for i, (t, c) in enumerate(zip(show, plt.get_cmap("plasma")(np.linspace(0, 0.85, 6)))):
    s = np.percentile(spectra[t], 99.5)
    ax.fill_between(wt, (spectra[t] - scatter[t]) / s + 1.4 * i, (spectra[t] + scatter[t]) / s + 1.4 * i, color=c, alpha=0.25, lw=0)
    ax.plot(wt, spectra[t] / s + 1.4 * i, color=c, lw=1)
    ax.text(9800, 1.4 * i + 1.07, f"{10 ** template_par['TEFF'][t]:.0f} K, log g = {template_par['LOGG'][t]:.1f}", ha="right", color=c)
ax.set(xlabel=r"wavelength ($\rm\AA$)", ylabel="flux + constant", yticks=[], xlim=(3600, 9824), ylim=(-0.1, 8.4))
plt.show()

# %% [markdown]
# ## 6. Comparison with the published templates
#
# The published file was made from the processed spectra in double precision, and the public library has them in single precision. The groups must be the same, and
# the spectra equal within the rounding.

# %%
with fits.open(TEMPLATES / f"desi-d57ts-obs-cl-{N_TEMPLATES}.fits") as h:
    published, table, members = h["SPECTRA"].data.astype(float), h["PARAMETERS"].data, Table(h["MEMBERS"].data)
    pdfs = {k: h[k].data for k in ("PDF_TEFF_LOGG", "PDF_MET_ALPHAM")}
same_groups = bool(np.array_equal(members["STAR_ID"], stars["STAR_ID"]) and np.array_equal(members["INPUT"], star_input) and np.array_equal(members["cluster"], groups[star_input]))
print("same inputs and groups:", same_groups)
print("largest difference of the spectra:", f"{np.abs(spectra - published).max():.1e}", "(the flux at 5500 A is about 1)")
print("largest differences of the parameters:", {k: f"{np.abs(np.asarray(template_par[k]) - table[k]).max():.0e}" for k in LABEL})
if not same_groups or np.abs(spectra - published).max() > 1e-4:
    raise ValueError("the templates are not those published")

# %% [markdown]
# ## 7. Distribution of the parameters
#
# Each template represents a distribution of stars and not a single star. The published files give this distribution as maps of pairs of parameters. They
# are built from the two DESI pipelines and the gravity obtained with *Gaia*, with the function `library.pdf_cubes` (see the article). The public table of stars has only the adopted values, so
# here we read the maps from the file instead of calculating them.
#
# The first column is the sum of all the templates; the others are three of them. The cross is the average value.

# %%
fig, ax = plt.subplots(2, 4, figsize=(14, 8))
chosen = [None, *order[[len(order) // 8, len(order) // 2, -2]]]
for row, (x, y) in enumerate((("TEFF", "LOGG"), ("MET", "ALPHAM"))):
    extent = (*library.DESI_PDF_LIMITS[x], *library.DESI_PDF_LIMITS[y])
    for a, t in zip(ax[row], chosen):
        image = pdfs[f"PDF_{x}_{y}"].sum(0) if t is None else pdfs[f"PDF_{x}_{y}"][t]
        shown = a.imshow(image / image.max(), origin="lower", extent=extent, aspect="auto", cmap="plasma", norm=PowerNorm(0.5, 0, 1))
        if t is not None:
            a.plot(table[x][t], table[y][t], "+", color="white", ms=17, mew=2.5)
        if row == 0:
            a.set_title("all" if t is None else f"{10 ** table['TEFF'][t]:.0f} K")
            a.invert_xaxis(); a.invert_yaxis()
        a.set_xlabel(LABEL[x])
    ax[row, 0].set_ylabel(LABEL[y])
fig.colorbar(shown, ax=ax, label="relative density")
plt.show()

# %% [markdown]
# ## 8. Other versions
#
# * The published files also have the fitted models of the same stars (`desi-d57ts-mod-cl-*.fits`): the same groups, with `MODEL` instead of `FLUX`.
# * The version without probable white dwarfs (`nowd`) uses the stars with log g < 6 only, and the clustering is repeated.
# * [Version 60](https://doi.org/10.5281/zenodo.25800489) contains more cool giants. It is not the standard set.
#
# To write a complete file, with the format of the LVM-DAP, use `scripts/build_two_stage.py`.
