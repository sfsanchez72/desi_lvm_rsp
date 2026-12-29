"""Print-size figure style for the article (MNRAS: column 3.32 in, page 6.97 in).

Figures are drawn at their printed size so that the font sizes below are the sizes on the page;
colours are the Okabe-Ito colour-blind-safe set, used at full saturation for contrast.
Presentation only: no data are changed.
"""
import matplotlib as mpl

COL_W = 3.32          # inches, one MNRAS column
PAGE_W = 6.97         # inches, full text width (figure*)

BLUE = "#0072B2"
VERMILLION = "#D55E00"
ORANGE = "#E69F00"
GREEN = "#009E73"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
YELLOW = "#F0E442"
INK = "#000000"
GREY = "#555555"
LIGHT = "#BBBBBB"

OBS, MOD = BLUE, VERMILLION            # observed / model pairs everywhere
CYCLE = (BLUE, VERMILLION, GREEN, PURPLE, ORANGE, SKY, INK)


def apply(base=8.0):
    mpl.rcParams.update({
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": base - 1, "ytick.labelsize": base - 1, "legend.fontsize": base - 1,
        "figure.titlesize": base + 1, "legend.frameon": True, "legend.framealpha": 0.9,
        "legend.edgecolor": LIGHT, "legend.borderpad": 0.3, "legend.handlelength": 1.4,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "lines.linewidth": 1.0, "axes.prop_cycle": mpl.cycler(color=list(CYCLE)),
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "figure.dpi": 100, "image.cmap": "viridis", "mathtext.default": "regular",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def label_box(ax, x, y, text, **kw):
    """Text in a white rounded box (readable over data), axes coordinates by default."""
    kw.setdefault("transform", ax.transAxes)
    kw.setdefault("va", "top"); kw.setdefault("ha", "left")
    return ax.text(x, y, text, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=LIGHT, lw=0.5, alpha=0.92),
                   zorder=10, **kw)


def white_magma(n=256):
    """Sequential map from white (zero density) to near-black through magma (high contrast)."""
    import numpy as np
    from matplotlib.colors import ListedColormap
    import matplotlib.pyplot as plt
    c = plt.get_cmap("magma_r")(np.linspace(0.0, 1.0, n))
    k = n // 8                                        # blend the lightest eighth into white
    t = np.linspace(0, 1, k)[:, None]
    c[:k, :3] = (1 - t) * 1.0 + t * c[k, :3]
    return ListedColormap(c, name="white_magma")
