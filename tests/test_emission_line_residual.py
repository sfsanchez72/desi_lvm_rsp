import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from desi_lvm_rsp.emission import line_residual     # noqa: E402

W = 3600.0 + 0.5 * np.arange(1000)
HE, CAK = 3970.07, 3933.66


def step():
    f = np.where(W < 3950, 1.0, 2.0)
    return f, np.ones(W.size), np.ones(W.size, bool)


def test_each_line_uses_its_own_scale():
    f, m, v = step()
    _, che, she = line_residual(W, f, m, v, HE)
    _, _, sca = line_residual(W, f, m, v, CAK)
    assert she == 2.0 and sca == 1.0                       # the shared array gave He the CaK scale
    assert np.allclose(che[np.abs(W - HE) < 10], she)


def test_invalid_pixels_and_window():
    f, m, v = step(); v[700:705] = False
    g, c, s = line_residual(W, f, m, v, HE)
    assert np.isnan(g[700:705]).all() and np.isnan(g[np.abs(W - HE) >= 100]).all()
    assert np.isnan(line_residual(W, f, m, v & False, HE)[2])
