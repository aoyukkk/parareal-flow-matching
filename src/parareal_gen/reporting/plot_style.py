from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns


TWO_COLUMN_WIDTH = 6.8
SINGLE_COLUMN_WIDTH = 3.3


def apply_publication_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "figure.dpi": 320,
            "savefig.dpi": 320,
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.constrained_layout.use": True,
        }
    )