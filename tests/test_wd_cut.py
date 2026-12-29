import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from apply_wd_cut import keep_mask


def test_keep_mask_boundary_and_nonfinite():
    assert keep_mask([4.5, 6.0, 6.0001, 8.0]).tolist() == [True, True, False, False]
    with pytest.raises(ValueError):
        keep_mask([4.0, np.nan])
