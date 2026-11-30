"""Shared matplotlib look for every figure in the book: sepia ink on parchment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import os, glob

for f in glob.glob(os.path.expanduser("~/.fonts/*.ttf")):
    fm.fontManager.addfont(f)

INK = "#2E2116"; INKSOFT = "#6B5A47"; FAINT = "#A8977F"
SANG = "#B03A26"; BLUE = "#1F5FA8"; OCHRE = "#B87A14"; PLUM = "#7A3A8C"; GREEN = "#2E8540"
PAL = [SANG, BLUE, OCHRE, PLUM, GREEN]           # validated categorical order
PARCH = "#FBF5E6"; VELLUM = "#F3EAD3"

def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INKSOFT, "ytick.color": INKSOFT,
        "axes.edgecolor": INKSOFT, "axes.linewidth": 0.8,
        "axes.facecolor": "none", "figure.facecolor": "none", "savefig.facecolor": "none",
        "savefig.transparent": True,
        "axes.grid": True, "grid.color": "#D9CBB0", "grid.linestyle": (0, (3, 3)), "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=PAL),
        "axes.titlesize": 12.5, "axes.titleweight": "normal", "axes.titlecolor": INK,
        "axes.titlepad": 8, "lines.linewidth": 2.0, "lines.markersize": 6,
        "legend.frameon": True, "legend.framealpha": 0.9, "legend.facecolor": PARCH,
        "legend.edgecolor": "#D9CBB0", "legend.fontsize": 9.5,
        "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "image.cmap": "copper",
    })

def fell(size=12, italic=True):
    """Font properties for handwritten-style notebook annotations."""
    name = "IM FELL English"
    return fm.FontProperties(family=name, style="italic" if italic else "normal", size=size)

def save(fig, name):
    os.makedirs("figs", exist_ok=True)
    fig.savefig(f"figs/{name}.pdf")
    plt.close(fig)

apply()
