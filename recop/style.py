"""
recop.style - shared colours, labels and figure helpers for the RecoP figures.

Names used on every figure:
  "R_eco, Reichstein 2005"       FLUXNET RECO_NT_VUT_REF (temperature-only night-time partitioning)
  "R_eco pulse"                  R_eco(p), this method
  "moisture corrected"           B_mc, the baseline with soil water held at its pre-rain level
  "missed by Reichstein 2005"    R_eco(p) minus Reichstein 2005 inside a pulse window
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DARK, BODY, GREY = "#1E2A26", "#3E4A46", "#B4B2A9"
STANDARD = "#6F7C78"        # Reichstein 2005
MODEL = "#1B4F72"           # R_eco(p)
FLUXPULSE = "#8A6FB0"       # FluxPulse (Nguyen et al. 2025)
PULSE_RED = "#C62828"       # pulse windows
RAIN = "#7FA7C4"
BACKGROUND = "#FFFFFF"

LABEL_REICHSTEIN = "$R_\\mathrm{eco}$, Reichstein 2005"
LABEL_RECOP = "$R_\\mathrm{eco}$ pulse"
LABEL_MC = "moisture corrected"
LABEL_MISSED = "missed by Reichstein 2005"
LABEL_FLUXPULSE = "FluxPulse (Nguyen et al. 2025)"
LABEL_NEE = "night NEE, measured"

G_C_PER_HALFHOUR = 1800 * 12.011e-6     # µmol CO2 m-2 s-1 over one half-hour -> g C m-2

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def apply_style(scale: float = 1.0) -> None:
    plt.rcParams.update({
        "font.family": ["Inter", "Arial", "DejaVu Sans"], "svg.fonttype": "none", "pdf.fonttype": 42,
        "font.size": 8 * scale, "axes.labelsize": 8 * scale, "xtick.labelsize": 7 * scale,
        "ytick.labelsize": 7 * scale, "legend.fontsize": 7 * scale, "axes.titlesize": 8 * scale,
        "text.color": BODY, "axes.labelcolor": BODY, "axes.edgecolor": BODY, "xtick.color": BODY,
        "ytick.color": BODY, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.facecolor": BACKGROUND, "figure.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND})


def save_png(fig, png: Path, dpi: int = 300, pdf: bool = False) -> Path:
    """Save (and close). If the file is open elsewhere (Windows), save under a timestamped name instead."""
    png = Path(png)
    png.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(png, dpi=dpi, bbox_inches="tight")
    except OSError:
        png = png.with_name(f"{png.stem}_{pd.Timestamp.now():%H%M%S}{png.suffix}")
        fig.savefig(png, dpi=dpi, bbox_inches="tight")
    if pdf:
        fig.savefig(png.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return png
