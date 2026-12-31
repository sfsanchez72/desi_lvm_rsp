#!/usr/bin/env python
"""D-63: the DESI templates of version 57 fitted with MaStar (c342) and with themselves (d342).   frames | run SET PART N"""
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mastar_templates_test as mt               # noqa: E402

mt.D = mt.rt.S / "desi_templates"
mt.SRC = {"342": mt.DESI.format(342)}
mt.SETS = {"c342": ("342", mt.M2, 30), "d342": ("342", mt.DESI, 30)}


def frames():
    import pandas as pd
    mt.frames(); t = pd.read_csv(mt.D / "truth_342.csv"); s = fits.getdata(mt.SRC["342"], "LSF_SIGMA")[:, :mt.rt.NW]
    for k in sorted(t.frame.unique()):                                  # D-50 convention: FWHM of the native width and the resampling
        ix = t[t.frame == k].sort_values("row").template.to_numpy()
        with fits.open(mt.D / f"mastar342_{k}.fits", mode="update") as h:
            h["LSF"].data = (np.hypot(s[ix], 0.27) * 2.354).astype(np.float32); h[0].header["COMMENT"] = "correction: these are DESI template spectra (D-63)"
            assert np.isfinite(h["LSF"].data).all() and np.isfinite(h["FLUX"].data).all()


if __name__ == "__main__":
    {"frames": frames, "run": mt.run}[sys.argv[1]](*sys.argv[2:])
