"""Figure style of the paper: colours, colour ramps and text settings.

Colours: Paul Tol's high-contrast scheme for the three gradings and two muted hues for
the Fig. 2 targets; every ramp is a ladder of fixed CIE lightness L* in one hue, so that
its steps stay distinct in greyscale. All text is typeset by LaTeX in Computer Modern,
as in the paper.
"""

from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

#: Paul Tol, "Colour schemes" (SRON/EPS/TN/09-002): high contrast and muted.
TOL = {"blue": "#004488", "red": "#BB5566", "yellow": "#DDAA33", "wine": "#882255", "teal": "#44AA99"}

DELAY, MULTITIME, DEGREE = TOL["blue"], TOL["red"], TOL["yellow"]
#: Gradings by symbol: J delay, S multi-time order, D degree.
GRADING_COLOUR = {"J": DELAY, "S": MULTITIME, "D": DEGREE}
GRADING_LS = {"J": "-", "S": "--", "D": "-."}
GRADING_NAME = {"J": "delay", "S": "multi-time", "D": "degree"}

INK = "#0b0b0b"
MUTED = "#52514e"
SURFACE = "#e6e5e1"
MASKED = "#d9d7d0"         # map cells without a value
#: Fig. 2 target hues.
TARGETS = (TOL["wine"], TOL["teal"])

#: Text sizes at print size (pt): axis names, ticks, legends, tight legends.
NAME_PT, TICK_PT, LEGEND_PT, LEGEND_SMALL_PT = 9.0, 8.0, 8.0, 7.5

#: Scripts at 70 % of the base size, drawn from the 7-pt designs, as in the paper.
LATEX_PREAMBLE = (
    r"\usepackage{amsmath}\usepackage{amssymb}"
    r"\DeclareMathSizes{8}{8}{5.6}{4}\DeclareMathSizes{8.5}{8.5}{5.95}{4.25}"
    r"\DeclareFontShape{OT1}{cmr}{m}{n}{<-8>cmr7<8-9>cmr8<9-10>cmr9<10-12>cmr10<12->cmr12}{}"
    r"\DeclareFontShape{OML}{cmm}{m}{it}{<-8>cmmi7<8-9>cmmi8<9-10>cmmi9<10-12>cmmi10<12->cmmi12}{}"
    r"\DeclareFontShape{OMS}{cmsy}{m}{n}{<-8>cmsy7<8-9>cmsy8<9-10>cmsy9<10->cmsy10}{}"
    r"\DeclareMathSizes{7.5}{7.5}{5.25}{3.75}\DeclareMathSizes{9}{9}{6.3}{4.5}"
)


def apply():
    """Set the paper's rcParams (call before creating a figure)."""
    mpl.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "text.usetex": True,
        "text.latex.preamble": LATEX_PREAMBLE,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": TICK_PT,
        "axes.labelsize": NAME_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": LEGEND_PT,
        "legend.title_fontsize": LEGEND_PT,
        "mathtext.fontset": "cm",
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.handletextpad": 0.5,
        "legend.labelspacing": 0.3,
        "legend.borderaxespad": 0.3,
        "lines.linewidth": 1.3,
        "lines.markersize": 3.5,
        "text.color": INK,
    })


# ------------------------------------------------------------------ colours

def tint(colour, f):
    """Mix ``colour`` with white: f = 1 is the colour, f = 0 white."""
    r, g, b = to_rgb(colour)
    return (1 - f + f * r, 1 - f + f * g, 1 - f + f * b)


def shade(colour, f):
    """Mix ``colour`` with black: f = 1 is the colour, f = 0 black."""
    r, g, b = to_rgb(colour)
    return (f * r, f * g, f * b)


def lightness(colour):
    """CIE L* of an sRGB colour (what a greyscale print keeps)."""
    rgb = np.array(to_rgb(colour))
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = float(lin @ [0.2126, 0.7152, 0.0722])
    return 116 * y ** (1 / 3) - 16 if y > 216 / 24389 else 24389 / 27 * y


def at_lightness(colour, target):
    """``colour`` mixed with white (lighter) or black (darker) to CIE L* = target."""
    mix = tint if target >= lightness(colour) else shade
    lo, hi = 0.0, 1.0
    for _ in range(50):
        f = 0.5 * (lo + hi)
        lighter = lightness(mix(colour, f)) > target
        lo, hi = (f, hi) if lighter == (mix is tint) else (lo, f)
    return mix(colour, 0.5 * (lo + hi))


def ramp(colour, n, light=82.0, dark=32.0):
    """n steps of one hue, light to dark, equally spaced in CIE L*."""
    return [at_lightness(colour, L) for L in np.linspace(light, dark, n)]


def cmap(colour):
    """Sequential colour map of one hue, from near white to dark."""
    return LinearSegmentedColormap.from_list(f"ramp{colour}", ramp(colour, 7, light=97.0, dark=25.0))


def split_colours(g):
    """Resolved / unresolved / unobserved (Fig. 10): two steps of the grading hue
    and the neutral surface."""
    c = GRADING_COLOUR[g]
    return {"resolved": at_lightness(c, 45.0), "unresolved": at_lightness(c, 72.0), "unobserved": SURFACE}


# ------------------------------------------------------------------ axes

def log_axis(ax, which="x"):
    """Log scale with numbers at the decades only (none at the minor ticks)."""
    axis = ax.xaxis if which == "x" else ax.yaxis
    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    axis.set_major_locator(LogLocator(base=10, numticks=12))
    axis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
    axis.set_minor_formatter(NullFormatter())


def plain_ticks(axis, ticks):
    """Explicit ticks written as plain numbers on a log axis."""
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())
