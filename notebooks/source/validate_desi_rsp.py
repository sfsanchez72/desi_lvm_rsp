# %% [markdown]
# # Validation of the DESI stellar templates
#
# This notebook shows the tests of the [templates, version 57](https://doi.org/10.5281/zenodo.25768488) of the LVM Data Analysis Pipeline (LVM-DAP):
#
# 1. the content of the files;
# 2. the recovery of known parameters from simulated spectra;
# 3. the analysis of individual stars of the MaStar library;
# 4. the comparison with the MaStar templates in LVM spectra.
#
# It does not run the LVM-DAP. The fits were made with version 2.1.6, with 342 templates and 36 for the non-linear parameters, by the scripts `recovery_test.py`,
# `mastar_templates_test.py` and `lvm_d60.py`, and their results are in `notebooks/data`. The method is described in the article (Sánchez, in preparation).
#
# **What these tests do not say.** Tests 2 to 4 compare scales of stellar parameters. They do not tell which scale is closer to the truth.

# %%
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

ROOT = Path.cwd() if (Path.cwd() / "src/desi_lvm_rsp").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from desi_lvm_rsp import figstyle

TEMPLATES = Path(os.environ.get("DESI_RSP_TEMPLATES", ROOT / "data/templates"))
DATA = ROOT / "notebooks/data"
figstyle.apply(20)
plt.rcParams.update({"figure.dpi": 55, "xtick.labelsize": 19, "ytick.labelsize": 19, "legend.fontsize": 19, "legend.frameon": False,
                     "axes.linewidth": 1.4, "figure.constrained_layout.use": True})
LABEL = {"lteff": r"log ($T_{\rm eff}$/K)", "logg": r"log $g$", "feh": "[Fe/H]", "afe": r"[$\alpha$/Fe]", "av": r"$A_V$ (mag)"}
NAME = {"lteff": "log Teff", "logg": "log g", "feh": "[Fe/H]", "afe": "[alpha/Fe]", "av": "A_V (mag)"}      # for the tables
PLASMA = plt.get_cmap("plasma")


def median_error(x, n=500, seed=1):
    """Median and its bootstrap error."""
    x, rng = np.asarray(x, float), np.random.default_rng(seed)
    return np.median(x), np.std([np.median(rng.choice(x, x.size)) for _ in range(n)])


def compare(ax, x, y, title, **style):
    """Points of one parameter against another, with the line of equal values."""
    ax.scatter(x, y, s=30, lw=0, alpha=0.7, rasterized=True, **style)
    lo, hi = np.percentile(np.concatenate([x, y]), [0.5, 99.5])
    lo, hi = min(lo, ax.get_xlim()[0]) if ax.lines else lo, max(hi, ax.get_xlim()[1]) if ax.lines else hi
    ax.plot([lo, hi], [lo, hi], color="k", lw=1.5)
    ax.set(xlim=(lo, hi), ylim=(lo, hi))
    ax.set_title(title)

# %% [markdown]
# ## 1. The files
#
# For each size: number of templates and stars, range of wavelengths, temperature of the coolest and hottest templates, and three checks: all the values are finite, the
# observed and model templates have the same groups, and the number of interpolated pixels.

# %%
rows = []
for n in (4, 12, 36, 108, 342):
    with fits.open(TEMPLATES / f"desi-d57ts-obs-cl-{n}.fits") as o, fits.open(TEMPLATES / f"desi-d57ts-mod-cl-{n}.fits") as m:
        head, teff, member = o[0].header, 10 ** o["PARAMETERS"].data["TEFF"], o["MEMBERS"].data
        last = head["CRVAL1"] + head["CDELT1"] * (head["NAXIS1"] - 1)
        rows.append({"templates": len(o[0].data), "stars": len(member), "first A": head["CRVAL1"], "last A": last, "coolest K": round(teff.min()), "hottest K": round(teff.max()),
                     "fewest stars": np.bincount(member["cluster"]).min(), "finite": all(np.isfinite(x[k].data).all() for x in (o, m) for k in ("SPECTRA", "ERROR", "LSF_SIGMA")),
                     "same groups": np.array_equal(member["cluster"], m["MEMBERS"].data["cluster"]), "interpolated": int((o["NCONTRIB"].data == 0).sum())})
files = pd.DataFrame(rows).set_index("templates")
if not (files["finite"] & files["same groups"]).all():
    raise ValueError("a file does not pass the checks")
files

# %% [markdown]
# ## 2. Recovery of known parameters
#
# Simulated LVM spectra of single DESI stars and of mixtures, made with stars that are **not** in the templates, were fitted with the LVM-DAP. This test was done
# with the previous version of the templates (56) and was not repeated with version 57, which has more hot stars.
#
# The stars of the simulations have parameters from the same DESI pipelines as the templates. The test then measures the consistency of the method. Cool giants
# are not tested, and only two of the stars are hotter than 10,000 K.

# %%
r = pd.read_csv(DATA / "recovery_v56.csv")
print(int((~r.fitted).sum()), "of", len(r), "spectra without a fit are not used")
r = r[r.fitted]
sets = [("single stars, S/N = 50", r[r.kind == "star"], "0.7")] + [(f"mixtures, S/N = {s}", r[(r.kind == "mix") & (r.sn == s)], PLASMA(c)) for s, c in ((5, 0.8), (20, 0.5), (100, 0.1))]
fig, ax = plt.subplots(1, 5, figsize=(22, 5.8))
for a, k in zip(ax, LABEL):
    for name, g, c in sets:
        compare(a, g[k], g["r_" + k], LABEL[k], color=c, label=name)
    a.set_xlabel("injected")
    a.locator_params(nbins=4)
ax[0].set_ylabel("recovered")
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, markerscale=2)
plt.show()

# %%
pd.DataFrame({name: {"spectra": str(len(g)), **{NAME[k]: "{:+.2f} ± {:.2f}".format(*median_error(g["r_" + k] - g[k])) for k in LABEL}} for name, g, _ in sets}).T.rename_axis("median of recovered minus injected")

# %% [markdown]
# ## 3. Stars of the MaStar library
#
# The 1235 spectra from which the MaStar templates were built, with noise for S/N = 50, were fitted with the DESI templates and, as a control, with the MaStar templates. The
# control is favourable to MaStar, because its templates are averages of the same spectra.
#
# With the DESI templates the gravity and [$\alpha$/Fe] are higher than the MaStar values. The control returns the MaStar scale for dwarfs, as expected.

# %%
t = pd.read_csv(DATA / "mastar_stars_v57.csv")
t = t[t.fitted]
fig, ax = plt.subplots(2, 4, figsize=(18, 10))
for row, (prefix, name) in enumerate((("r_", "DESI templates"), ("c_", "MaStar templates"))):
    for a, k in zip(ax[row], list(LABEL)[:4]):
        compare(a, t[k], t[prefix + k], LABEL[k] if row == 0 else "", color=PLASMA(0.1 if row == 0 else 0.6))
        a.locator_params(nbins=4)
        a.set_xlabel("MaStar label" if row else "")
    ax[row, 0].set_ylabel(name)
plt.show()

# %%
teff, giant = 10 ** t.lteff, t.logg < 3.5
types = {"all": giant | ~giant, "giants (log g < 3.5)": giant, "dwarfs < 5000 K": ~giant & (teff < 5000), "dwarfs 5000-7000 K": ~giant & teff.between(5000, 7000, inclusive="left"), "dwarfs > 7000 K": ~giant & (teff >= 7000)}
rows = []
for name, q in types.items():
    for prefix, library_name in (("r_", "DESI"), ("c_", "MaStar")):
        g = t[q]
        rows.append({"stars": name, "N": len(g), "templates": library_name, "Teff (K)": f"{np.median(10 ** g[prefix + 'lteff'] - 10 ** g.lteff):+.0f}",
                     **{NAME[k]: "{:+.2f} ± {:.2f}".format(*median_error(g[prefix + k] - g[k])) for k in ("logg", "feh", "afe")}})
pd.DataFrame(rows).set_index(["stars", "N", "templates"])

# %% [markdown]
# **The coolest giants.** Version 57 has almost no giants cooler than 3700 K, and confuses the coolest MaStar giants with dwarfs. The fits are very bad, so they can be
# recognized by their $\chi^2$. [Version 60](https://doi.org/10.5281/zenodo.25800489) fits them as giants, although the fits are still poor (appendix of the article).

# %%
cool = giant & (teff < 3500)
print(int(cool.sum()), "giants below 3500 K; fitted with log g >= 3.5:", int((t.r_logg[cool] >= 3.5).sum()), "with DESI,", int((t.c_logg[cool] >= 3.5).sum()), "with MaStar")
print("median reduced chi2:", round(t.chi2[cool].median(), 1), "with DESI,", round(t.c_chi2[cool].median(), 1), "with MaStar; all the stars:", round(t.chi2.median(), 2), "and", round(t.c_chi2.median(), 2))

# %% [markdown]
# ## 4. LVM spectra
#
# The same 270 spectra of 15 LVM exposures, with S/N $\geq$ 10, were fitted with the DESI and the MaStar templates (corrected version, [Zenodo](https://doi.org/10.5281/zenodo.25771943)). The table gives the median of DESI minus MaStar;
# the errors are from a bootstrap over the exposures, because the spectra of one exposure are not independent. The exposures are numbered from 1 to 15 in random order.

# %%
d = pd.read_csv(DATA / "lvm_exposures_v57.csv")
names = {"teff": r"$T_{\rm eff}$ (K)", "logg": LABEL["logg"], "feh": LABEL["feh"], "afe": LABEL["afe"], "av": LABEL["av"]}


def by_exposure(g, column, n=5000, seed=1):
    """Median of all the spectra; the error is from a bootstrap over the exposures."""
    parts, rng = [x[column].dropna().to_numpy() for _, x in g.groupby("exposure")], np.random.default_rng(seed)
    draws = [np.median(np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))])) for _ in range(n)]
    return np.median(np.concatenate(parts)), np.std(draws), sum(np.median(p) > 0 for p in parts)


rows = {}
for name, g in d.groupby("templates"):
    ratio = median_error(g.groupby("exposure").chi2_ratio.median())
    rows[name] = {"spectra": len(g), "exposures": g.exposure.nunique(), r"chi2 ratio": "{:.3f} ± {:.3f}".format(*ratio),
                  **{{**NAME, "teff": "Teff (K)"}[k]: ("{:+.0f} ± {:.0f} ({} of 15)" if k == "teff" else "{:+.2f} ± {:.2f} ({} of 15)").format(*by_exposure(g, k)) for k in names}}
pd.DataFrame(rows).rename_axis("DESI minus MaStar (exposures with positive difference)")

# %%
fig, ax = plt.subplots(1, 5, figsize=(22, 5.8))
g = d[d.templates == "empirical"]
for a, k in zip(ax, ("chi2_ratio", "teff", "logg", "feh", "afe")):
    q = g.groupby("exposure")[k].quantile([0.16, 0.5, 0.84]).unstack().sort_values(0.5)
    y = np.arange(len(q))
    a.errorbar(q[0.5], y, xerr=[q[0.5] - q[0.16], q[0.84] - q[0.5]], fmt="o", ms=9, color=PLASMA(0.1), ecolor=PLASMA(0.6), elinewidth=2)
    a.axvline(1 if k == "chi2_ratio" else 0, color="k", lw=1.5, ls="--")
    a.set(yticks=[], xlabel=r"$\chi^2$ ratio" if k == "chi2_ratio" else r"$\Delta$ " + names[k])
    a.locator_params(axis="x", nbins=4)
ax[0].set_ylabel("exposures, in order")
plt.show()

# %% [markdown]
# ## Conclusions
#
# * Both libraries describe the LVM spectra equally well.
# * The stellar parameters change: with DESI the temperature, the gravity and [$\alpha$/Fe] are higher, and [Fe/H] is lower. Then, parameters obtained with different templates should not be
#   compared directly.
# * The parameters of the coolest giants (below 3500 K) are not reliable with the standard set.
#
# Not tested: hot stars and cool giants with simulated spectra, and the errors of the sky subtraction and flux calibration.
