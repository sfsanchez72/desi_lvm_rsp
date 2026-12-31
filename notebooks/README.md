# Notebooks of the DESI stellar templates

| Notebook | Content |
|---|---|
| `build_desi_rsp` | Construction of the templates from the public library of stars, and comparison with the published files |
| `validate_desi_rsp` | Tests: files, simulated spectra, MaStar stars, and LVM spectra |

The first one needs the library of stars ([Zenodo](https://doi.org/10.5281/zenodo.25758539), files `stars` and `rest`, 4.8 GB). Both need the
[templates, version 57](https://doi.org/10.5281/zenodo.25768488). Give the directories with `DESI_RSP_INPUT` and `DESI_RSP_TEMPLATES`:

```bash
export DESI_RSP_INPUT=/path/to/library DESI_RSP_TEMPLATES=/path/to/templates
jupyter lab notebooks/build_desi_rsp.ipynb
```

The tables in `data` are results of the tests described in the article.

Do not edit the `.ipynb` files. They are created from `source/NAME.py`, in the format of the notebooks of the LVM-DAP:

```bash
python notebooks/build_notebooks.py --execute NAME      # without NAME, both
```
