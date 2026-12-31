# DESI stellar templates for the LVM Data Analysis Pipeline

Code used to build and test resolved stellar population (RSP) templates for the Data Analysis Pipeline of the SDSS-V
Local Volume Mapper (LVM-DAP) from spectra of the first data release of DESI. The method and the tests are described in the
accompanying article (Sánchez, in preparation).

| Product | DOI |
|---|---|
| Templates, version 57 | [10.5281/zenodo.25768488](https://doi.org/10.5281/zenodo.25768488) |
| Templates with more cool giants, version 60 (not the standard set) | [10.5281/zenodo.25800489](https://doi.org/10.5281/zenodo.25800489) |
| Previous templates, version 48 | [10.5281/zenodo.24582771](https://doi.org/10.5281/zenodo.24582771) |
| Input stellar library of version 57 (22,255 stars) | [10.5281/zenodo.25758539](https://doi.org/10.5281/zenodo.25758539) |
| MaStar templates with the corrected first wavelength | [10.5281/zenodo.25771943](https://doi.org/10.5281/zenodo.25771943) |

The templates can be used without this code.

## Contents

- `src/desi_lvm_rsp`: functions for the selection, retrieval, processing, extinction and construction of the libraries
- `scripts`: the steps of the analysis; each file starts with a description of what it does
- `docs/sphinx`: documentation: products, use with the LVM-DAP, file format, construction, tests and limitations
- `notebooks`: construction of the templates from the public library of stars, and results of the tests (see `notebooks/README.md`)
- `tests`: unit tests
- `config/project.yaml`: limits of the selection

## Main steps

1. Selection: `select_catalog.py`, `apply_sn_selection.py`, `apply_quality_selection.py`, `propose_binning.py`
2. Hot stars: `select_hot_candidates.py`, `select_d56.py`, `select_d57.py`. Cool giants of version 60: `select_d60.py`
3. Spectra: `retrieve_pilot.py`, `assemble_pilot.py`
4. Stars with emission lines: `emission_line_screen.py`, `apply_emission_cut.py`, `select_refill.py`, `apply_refill.py`, `clean_emission.py`, `clean_d57.py`
5. Templates: `build_two_stage.py`, `apply_wd_cut.py` (version without probable white dwarfs), `validate_two_stage.py`; `build_gap5.py` for the libraries with gaps of 5 or 6 pixels
6. Tests: `run_mastar_test.py`, `lvm_d57_test.py`, `lvm_d60.py`, `lvm_paper_numbers.py`, `recovery_test.py`, `recovery_analysis.py`, `recovery_v57.py`, `recovery_compare.py`,
   `mastar_templates_test.py`, `desi_templates_test.py`, `symmetric_compare.py`

The scripts record the analysis as it was done and are not a general package: several expect the files written by earlier
steps, which are not included. Labels such as D-57 in the code are the numbers of the decisions taken during the project.
D-57 is the standard version of the templates and D-60 the set with more cool giants.

## Installation

```bash
conda env create -f environment.yml
conda activate desi-lvm-rsp
python -m pytest
python -m sphinx -b html docs/sphinx docs/sphinx/_build/html      # documentation
```

Tests that need the DESI catalogue, the MaStar library or the LVM-DAP are skipped if these are not available.

The validation compares the format of the files with a MaStar template of 12 clusters, `references/mstar-stlib-cl-12.fits.gz`,
which is not included.

## Data and variables

The stellar catalogue `mwsall-pix-iron.fits` and the spectra are public in the [DESI data release 1](https://data.desi.lbl.gov/doc/releases/dr1/).
Locations are given with environment variables:

| Variable | Content |
|---|---|
| `DESI_MWSALL` | DESI DR1 stellar catalogue |
| `DESI_RSP_STORAGE` | directory for the retrieved and processed spectra |
| `LVMDAP_ENV`, `LVMDAP_SITE`, `LVMDAP_WORKDIR` | LVM-DAP environment, packages and working directory |
| `LVM_REDUX`, `LVMDAP_PRODUCTS`, `LVMDAP_ANALYSIS` | LVM reduced frames and LVM-DAP files (only for the tests with LVM data) |
| `MASTAR_DIR`, `MASTAR_INPUT` | MaStar libraries (only for comparisons) |

## Use of AI

This code was created with the help of AI tools.

## Licence

MIT, see `LICENSE`. The DESI data have their own licence (CC BY 4.0) and acknowledgements.
