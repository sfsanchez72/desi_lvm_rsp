"""Load RSP libraries with LVM-DAP StellarModels (read-only import; run in the lvmdap env).

Usage: <lvmdap-env python> scripts/check_lvmdap_load.py FILE [FILE ...]
"""
import sys

import lvmdap
import numpy as np
from lvmdap.modelling.ingredients import StellarModels

print("lvmdap", getattr(lvmdap, "__version__", "?"), lvmdap.__file__)
for f in sys.argv[1:]:
    sm = StellarModels(f)
    w = sm.wavelength
    print(f, {k: getattr(sm, k) for k in ("n_models", "n_wave", "wavenorm")},
          "wave", (float(w[0]), float(w[-1]), len(w)), "step", float(np.median(np.diff(w))),
          "flux finite", bool(np.all(np.isfinite(sm.flux_models))),
          "teff range", (float(np.min(sm.teff_models)), float(np.max(sm.teff_models))),
          "M/L finite", bool(np.all(np.isfinite(sm.mass_to_light))))
