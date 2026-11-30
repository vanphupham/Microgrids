"""Section 1.8: IEEE figure style (serif, 8 pt, 600 dpi) and helpers shared by the figures."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

STYLE = {"DET": ("#4D4D4D", "o"), "DMPC": ("#CC79A7", "v"), "SO": ("#0072B2", "s"),
         "CVaR": ("#56B4E9", "X"), "RO-B": ("#D55E00", "^"), "RO-2S": ("#F0A000", "<"),
         "DRO": ("#E69F00", "P"), "RMPC": ("#009E73", "D"), "ORACLE": ("#000000", "*")}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
    "legend.frameon": False, "legend.handlelength": 2.4, "legend.columnspacing": 1.2,
    "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42})
TEXT_W_IN = 6.3
CI_LABEL = "95% CI"


def panel(ax, i, text="", inside=False):
    # panel label '(a) text' below the x label, or inside the upper-left corner
    lab = f"({'abcdefghijklmnopqrstuvwxyz'[i]})" + (f" {text}" if text else "")
    if inside:
        ax.text(0.015, 0.97, lab, transform=ax.transAxes, ha="left", va="top", fontsize=8,
                bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))
    else:
        ax.set_xlabel((ax.get_xlabel() + "\n" if ax.get_xlabel() else "") + lab)


def _style(method):
    base = method.split("@")[0]
    return STYLE.get(base, ("#999999", "o"))


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
