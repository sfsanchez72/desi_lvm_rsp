"""Stage-1 bin parameters (binning.stage1_parameters, MaStar_Library.ipynb cell 43)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from desi_lvm_rsp import binning as bn      # noqa: E402


def test_means_std_ddof0_and_zero_replacement():
    org = {"TEFF": np.array([3.70, 3.72, 3.74, 3.80, 3.90]), "LOGG": np.array([4.0, 4.2, 4.4, 2.0, 1.0]),
           "MET": np.array([0.0, 0.0, 0.0, -1.0, -1.2]), "ALPHAM": np.array([0.1, 0.1, 0.1, 0.3, 0.2]),
           "FNORM": np.array([1.0, 2.0, 3.0, 4.0, 5.0])}
    inp = np.array([0, 0, 0, 1, 2])          # one 3-star bin, two single-star inputs
    p = bn.stage1_parameters(org, inp)
    assert p["N_ST"].tolist() == [3, 1, 1]
    assert np.allclose(p["TEFF"], [3.72, 3.80, 3.90]) and np.allclose(p["FNORM"], [2.0, 4.0, 5.0])
    s = np.std([3.70, 3.72, 3.74])
    assert np.allclose(p["e_TEFF"], [s, s, s])           # singletons: 0 -> mean of the non-zero
    assert np.allclose(p["e_MET"], [0.0, 0.0, 0.0])      # all zero: left as is (nothing to average)
    assert "e_FNORM" not in p


def test_input_indices_must_be_contiguous():
    with pytest.raises(ValueError):
        bn.stage1_parameters({k: np.ones(2) for k in bn.STAGE1_KEYS}, np.array([0, 2]))
