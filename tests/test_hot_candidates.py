import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_classes_separate_luminous_stars_from_white_dwarfs():
    from select_hot_candidates import classes
    # luminous B star, white dwarf, distant hot star (no parallax), same but fainter and cooler, repeat observation
    a = lambda *x: np.array(x, float)
    c = classes(a(16000, 16000, 16000, 13000, 16000), a(4, 8, 4, 4, 4), a(15000, 15000, 15000, 12000, 15000), a(0.2, -0.2, -0.2, 0, 0.2),
                a(12, 16, 16, 16, 12), a(1, 20, 0.05, 0.05, 1), a(0.05, 0.05, 0.05, 0.05, 0.05), a(80, 80, 30, 30, 80),
                np.array([1, 1, 1, 1, 0], bool), np.ones(5, bool))
    assert [c[k].tolist() for k in "ABCD"] == [[True] + [False] * 4, [False] * 5, [False, False, True, False, False], [False] * 5]
