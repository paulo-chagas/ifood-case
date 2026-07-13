"""Shared matplotlib/seaborn styling for the case-study notebooks.

Palette follows a categorical/sequential/status split (fixed hue order for
identity, single-hue ramp for magnitude, reserved colors for good/bad status)
instead of default matplotlib cycling, so charts read consistently across both
notebooks.
"""

import matplotlib.pyplot as plt
import seaborn as sns

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
SURFACE = "#fcfcfb"

CATEGORICAL = ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e34948"]
SEQUENTIAL_BLUE = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
STATUS_GOOD = "#0ca30c"
STATUS_MUTED = "#898781"
DIVERGING = ("#2a78d6", "#e34948")

OFFER_TYPE_COLORS = {
    "bogo": CATEGORICAL[0],
    "discount": CATEGORICAL[1],
    "informational": CATEGORICAL[2],
}
SUCCESS_COLORS = {True: STATUS_GOOD, False: STATUS_MUTED}


def set_style() -> None:
    sns.set_theme(style="white")
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRIDLINE,
            "axes.labelcolor": INK_SECONDARY,
            "axes.grid": True,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.8,
            "text.color": INK_PRIMARY,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
