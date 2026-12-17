"""Draw the paper's 28 figure panels from the data files.

    python scripts/plot_figures.py                       # every figure, data/ -> figures/
    python scripts/plot_figures.py --only 2 3 --png /tmp/png
    python scripts/plot_figures.py --data tests/golden   # the reference values

Each figure reads one file of the data folder and nothing else. Every panel is drawn
at the width at which LaTeX includes it, with its axes box at fixed margins, and saved
without a tight bounding box. Text is typeset by LaTeX (usetex), as in the paper.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

from qrc import params, style

# ------------------------------------------------------------------ constants
ROOT = Path(__file__).resolve().parents[1]
#: REVTeX two-column, 10 pt: \textwidth = 510 pt, \columnwidth = 246 pt.
TEXTWIDTH = 510 / 72.27
COLUMNWIDTH = 246 / 72.27
W_ROW3 = 0.325 * TEXTWIDTH      # one panel of Figs. 3, 5, 7, 8, 10, 11, 13
W_FIG2 = 0.45 * TEXTWIDTH
W_FIG14 = 0.49 * TEXTWIDTH
W_COL = COLUMNWIDTH             # Figs. 4, 6, 9

GRADINGS, KPLOT, ORDERS, ORDER_SPLIT = params.GRADINGS, params.KPLOT, params.ORDERS, params.ORDER_SPLIT
KTICKS = {"J": [1, 10, 20, 30, 40, 50, 60], "S": [1, 2, 4, 6, 8, 10, 12, 14], "D": [1, 5, 10, 15, 20]}
#: Classes of Figs. 7 and 11: first and last sector, None = no upper end.
CLASSES = {g: tuple(zip(first, [f - 1 for f in first[1:]] + [None])) for g, first in params.CLASSES.items()}
CLASS_NCOL = {"J": 4, "S": 4, "D": 3}
REF_POINT = (params.REF["dt"], params.REF["gamma"])   # circled in Fig. 5
TOPO_NAME = {"chain": "open chain", "ring": "ring", "all": "all-to-all"}
TOPO_LS = {"chain": (0, (4, 1.6)), "ring": (0, (1.2, 1.2)), "all": "-"}
TOPO_L = {"chain": 74.0, "ring": 54.0, "all": 34.0}
TOPO_MARKER = {"chain": "s", "ring": "^", "all": "o"}
TARGET_TEX = {"P1(u-3)": r"$P_1(u_{-3})$", "P2(u-1)P1(u-2)": r"$P_2(u_{-1})P_1(u_{-2})$"}
DT_NAME = r"time step $\Delta t$"
N_SHOTS = r"N_{\mathrm{shots}}"
PNG_DPI = 150


# ------------------------------------------------------------------ frames, output

@dataclass(frozen=True)
class Frame:
    """A panel of ``width`` x ``height`` in whose axes box sits at fixed margins (in),
    the same in every panel of a figure so that they line up in LaTeX.
    ``cbar``: (pad, width) of a colour bar right of the axes box."""

    width: float
    height: float
    left: float
    bottom: float
    right: float = 0.08
    top: float = 0.08
    cbar: tuple | None = None

    def new(self):
        style.apply()
        fig = plt.figure(figsize=(self.width, self.height))
        w = self.width - self.left - self.right
        h = self.height - self.bottom - self.top
        ax = fig.add_axes([self.left / self.width, self.bottom / self.height, w / self.width, h / self.height])
        if self.cbar is None:
            return fig, ax
        pad, cw = self.cbar
        cax = fig.add_axes([(self.width - self.right + pad) / self.width, self.bottom / self.height,
                            cw / self.width, h / self.height])
        return fig, ax, cax


def save(fig, name, out, png):
    """``out/name.pdf``, and ``png/name.png`` if asked."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", format="pdf")
    if png is not None:
        png.mkdir(parents=True, exist_ok=True)
        fig.savefig(png / f"{name}.png", format="png", dpi=PNG_DPI)
    plt.close(fig)


def load(data, name):
    """The arrays of ``data/name.npz`` as a dict."""
    with np.load(data / f"{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ helpers

def legend_above(ax, handles, texts, *, ncol, fontsize=style.LEGEND_PT, title=None, on_figure=False, **kw):
    """A legend in the top margin, centred over the axes box, or over the whole
    canvas when ``on_figure`` (a wide legend then uses the left margin too)."""
    kw = {"columnspacing": 0.8, "handlelength": 1.6, "handletextpad": 0.4, **kw}
    if on_figure:
        x0, y0, w, h = ax.get_position().bounds
        anchor = {"bbox_to_anchor": (0.5, y0 + h + 0.02 * h), "bbox_transform": ax.figure.transFigure}
    else:
        anchor = {"bbox_to_anchor": (0.5, 1.02)}
    leg = ax.legend(handles, texts, loc="lower center", ncol=ncol, borderaxespad=0.0, fontsize=fontsize,
                    title=title, title_fontsize=fontsize, **anchor, **kw)
    if title:
        leg._legend_box.align = "left"
    return leg


def row_major(handles, texts, ncol):
    """Reorder legend entries so that matplotlib's column-major fill reads row by row."""
    n = len(handles)
    nrow = -(-n // ncol)
    order = [r * ncol + c for c in range(ncol) for r in range(nrow) if r * ncol + c < n]
    return [handles[i] for i in order], [texts[i] for i in order]


def class_names(g):
    return [f"{lo}" if lo == hi else (rf"$\geq {lo}$" if hi is None else f"{lo}--{hi}") for lo, hi in CLASSES[g]]


def class_colours(g):
    """One step of the grading hue per class, light (low k) to dark (high k)."""
    n = len(CLASSES[g])
    return style.ramp(style.GRADING_COLOUR[g], n, *((90.0, 20.0) if n >= 6 else ()))


def class_legend(ax, g):
    ncol = CLASS_NCOL[g]
    h, t = row_major(*ax.get_legend_handles_labels(), ncol)
    legend_above(ax, h, t, ncol=ncol, fontsize=style.LEGEND_SMALL_PT, title=rf"{style.GRADING_NAME[g]} ${g}$",
                 on_figure=True, columnspacing=0.6, handlelength=1.0, handletextpad=0.3)


def edges(x):
    """Cell edges of a log-spaced grid: log midpoints, extended by half a step."""
    lx = np.log(x)
    mid = 0.5 * (lx[1:] + lx[:-1])
    return np.exp(np.concatenate([[lx[0] - (mid[0] - lx[0])], mid, [lx[-1] + (lx[-1] - mid[-1])]]))


def k_axis(ax, g):
    ax.set_xlim(0.3, KPLOT[g] + 0.7)
    ax.xaxis.set_major_locator(FixedLocator(KTICKS[g]))
    ax.set_xlabel(rf"{style.GRADING_NAME[g]} ${g}$")


def leading(c):
    """The entries of c before its first NaN (golden chains end with NaN)."""
    c = np.asarray(c, dtype=float)
    bad = np.flatnonzero(~np.isfinite(c))
    return c[:bad[0]] if bad.size else c


def profile(c, g):
    """C_k for k = 1 ... KPLOT[g]."""
    c = leading(c)[:KPLOT[g]]
    assert c.size == KPLOT[g], f"profile {g} has only {c.size} finite sectors"
    return np.arange(1, c.size + 1), c


def power_fit(t, dev):
    """Exponent and intercept of log(dev) = slope log(t) + icpt over dev > 0."""
    ok = dev > 0
    slope, icpt = np.polyfit(np.log(t[ok]), np.log(dev[ok]), 1)
    return slope, icpt


# =================================================================== Fig. 2

F2 = Frame(W_FIG2, 2.30, left=0.50, bottom=0.40)
EXACT_STYLE = {"color": "0.35", "ls": ":", "lw": 0.9}
FIT_LW = 0.8


def fig02(data, out, png):
    z = load(data, "trajectories")
    t, names, exact = z["T"], [str(s) for s in z["targets"][:2]], z["exact"]
    sc = z["scores"][:, :, :2, :]                    # (stream, T, target, train/test)
    mean, std = sc.mean(0), sc.std(0)
    styles = (("-", "o", True), ("--", "s", False))  # train, test

    def target_handles():
        return [Line2D([], [], color=style.TARGETS[i], lw=1.3, label=TARGET_TEX[n]) for i, n in enumerate(names)]

    # (a) capacity against T
    fig, ax = F2.new()
    for i in range(2):
        col = style.TARGETS[i]
        for j, (ls, mk, filled) in enumerate(styles):
            m, s = mean[:, i, j], std[:, i, j]
            ax.fill_between(t, m - s, m + s, color=col, alpha=0.13, lw=0)
            ax.plot(t, m, ls=ls, marker=mk, mfc=col if filled else "white", color=col, ms=3)
        ax.axhline(exact[i], **EXACT_STYLE)
    style.log_axis(ax, "x")
    ax.set_xlim(t[0] * 0.92, t[-1] * 1.08)
    ax.set_xlabel(r"training length $T$")
    ax.set_ylabel("capacity")
    h = target_handles() + [
        Line2D([], [], color=style.MUTED, ls="-", marker="o", ms=3, label="train"),
        Line2D([], [], color=style.MUTED, ls="--", marker="s", mfc="white", ms=3, label="test"),
        Line2D([], [], **EXACT_STYLE, label="exact")]
    ax.legend(handles=h, loc="lower right", ncol=2, columnspacing=1.0)
    save(fig, "fig02a_verification_capacity", out, png)

    # (b) relative error: data as markers, power-law fits as thin lines
    fig, ax = F2.new()
    for i in range(2):
        col = style.TARGETS[i]
        for j, (_, mk, filled) in enumerate(styles):
            dev = np.abs(mean[:, i, j] - exact[i]) / exact[i]
            ax.plot(t, dev, ls="none", marker=mk, mfc=col if filled else "white", color=col, ms=3.5)
            slope, icpt = power_fit(t, dev)
            ax.plot(t, np.exp(icpt) * t ** slope, ls="-", color=col, lw=FIT_LW)
    style.log_axis(ax, "x")
    style.log_axis(ax, "y")
    ax.set_xlabel(r"training length $T$")
    ax.set_ylabel("relative error")
    h = target_handles() + [
        Line2D([], [], color=style.MUTED, ls="none", marker="o", ms=3, label="train"),
        Line2D([], [], color=style.MUTED, ls="none", marker="s", mfc="white", ms=3, label="test"),
        Line2D([], [], color=style.MUTED, lw=FIT_LW, label="power-law fit")]
    ax.legend(handles=h, loc="lower left", ncol=1)
    save(fig, "fig02b_verification_error", out, png)


# =================================================================== Fig. 3

F3 = Frame(W_ROW3, 1.94, left=0.47, bottom=0.40)


def fig03(data, out, png):
    z = load(data, "reference")
    for i, (g, p) in enumerate(zip(GRADINGS, "abc")):
        k, c = profile(z[f"C_{g}"], g)
        col = style.GRADING_COLOUR[g]
        mu, sd = float(z["mean"][i]), float(z["std"][i])
        fig, ax = F3.new()
        ax.axvspan(max(mu - sd, 0.5), mu + sd, color=style.tint(col, 0.22), lw=0, zorder=0)
        ax.bar(k, c, width=0.82, color=col, lw=0, zorder=2)
        ax.axvline(mu, color=style.INK, ls=(0, (3, 2)), lw=1.0, zorder=3)
        k_axis(ax, g)
        ax.set_ylabel(rf"capacity $C_{g}$")
        h = [Patch(color=col, label=rf"$C_{g}$"),
             Line2D([], [], color=style.INK, ls=(0, (3, 2)), lw=1.0, label=rf"$\langle {g}\rangle$"),
             Patch(color=style.tint(col, 0.22), label=rf"$\pm\sigma_{g}$")]
        ax.legend(handles=h, loc="upper right")
        save(fig, f"fig03{p}_profile_{g}", out, png)


# =================================================================== Fig. 4

F4 = Frame(W_COL, 2.50, left=0.50, bottom=0.40, top=0.42)


def fig04(data, out, png):
    z = load(data, "dt_sweep")
    dt, mean = z["dt"], z["mean"]
    fig, ax = F4.new()
    for i, g in enumerate(GRADINGS):
        ax.plot(dt, mean[:, i], color=style.GRADING_COLOUR[g], ls=style.GRADING_LS[g], label=rf"$\langle {g}\rangle$")
    ax.plot(dt, dt * mean[:, 0], color=style.INK, ls=":", label=r"$\Delta t\langle J\rangle$ (physical time)")
    style.log_axis(ax, "x")
    style.plain_ticks(ax.xaxis, [0.1, 0.3, 1, 3, 10])
    style.log_axis(ax, "y")
    ax.set_ylim(bottom=0.8)
    ax.set_xlim(dt[0], dt[-1])
    ax.set_xlabel(DT_NAME)
    ax.set_ylabel("profile mean")
    legend_above(ax, *ax.get_legend_handles_labels(), ncol=4, columnspacing=0.9, handlelength=1.5)
    save(fig, "fig04_means_vs_dt", out, png)


# =================================================================== Fig. 5

F5 = Frame(W_ROW3, 1.94, left=0.50, bottom=0.40, right=0.42, top=0.26, cbar=(0.07, 0.08))


def fig05(data, out, png):
    z = load(data, "dt_gamma_map")
    dts, gms, mean = z["dt"], z["gamma"], z["mean"]      # mean[gamma, dt, grading]
    panels = (("a", mean[..., 0], "J", True, r"$\langle J\rangle$", "fig05a_map_J"),
              ("b", mean[..., 1], "S", False, r"$\langle S\rangle$", "fig05b_map_S"),
              ("c", mean[..., 2] - mean[..., 1], "D", False, r"$\langle D-S\rangle$", "fig05c_map_D_minus_S"))
    for p, v, g, log, title, name in panels:
        fig, ax, cax = F5.new()
        cm = style.cmap(style.GRADING_COLOUR[g])
        cm.set_bad(style.MASKED)
        lo, hi = np.nanmin(v), np.nanmax(v)
        norm = LogNorm(lo, hi) if log else Normalize(lo, hi)
        mesh = ax.pcolormesh(edges(dts), edges(gms), np.ma.masked_invalid(v), cmap=cm, norm=norm,
                             shading="flat", edgecolor="white", linewidth=0.3)
        ax.plot([REF_POINT[0]], [REF_POINT[1]], marker="o", mfc="none", mec=style.INK, ms=6, mew=1.0)
        style.log_axis(ax, "x")
        style.log_axis(ax, "y")
        style.plain_ticks(ax.xaxis, [0.1, 1, 10])
        style.plain_ticks(ax.yaxis, list(gms))
        ax.set_xlabel(DT_NAME)
        ax.set_ylabel(r"dissipation rate $\gamma$")
        cb = fig.colorbar(mesh, cax=cax)
        cb.outline.set_linewidth(0.5)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
        if log:
            ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000) if lo <= t <= hi]
            cb.ax.yaxis.set_major_locator(FixedLocator(ticks))
            cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
            cb.ax.yaxis.set_minor_formatter(NullFormatter())
        cax.set_title(title, fontsize=style.NAME_PT, pad=4)
        save(fig, name, out, png)


# =================================================================== Fig. 6

F6 = Frame(W_COL, 2.40, left=0.55, bottom=0.40, top=0.30)


def fig06(data, out, png):
    z = load(data, "size")
    nq, R = z["n_q"], z["R"]
    fig, ax = F6.new()
    ax.plot(nq, 4.0 ** nq - 1, color=style.INK, ls=(0, (4, 2)), lw=0.9, label=r"$4^{n_q}-1$")
    ax.plot(nq, R, ls="none", marker="o", ms=4.2, mfc=style.INK, mec=style.INK, color=style.INK,
            label=r"computed $R$", zorder=3)
    if R[1] == 9:
        ax.annotate(r"$R=9$, exchange-symmetric", xy=(2, 9), xytext=(2.2, 3.2), fontsize=style.LEGEND_PT,
                    va="center", ha="left",
                    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": style.MUTED, "shrinkA": 1, "shrinkB": 3})
    style.log_axis(ax, "y")
    ax.set_xticks(nq)
    ax.set_xlim(0.6, 4.4)
    ax.set_ylim(2, 400)
    ax.set_xlabel(r"number of qubits $n_q$")
    ax.set_ylabel(r"total capacity $R$")
    legend_above(ax, *ax.get_legend_handles_labels(), ncol=2, columnspacing=1.5)
    save(fig, "fig06_R_vs_nq", out, png)


# ============================================================ Figs. 7 and 11
#: Stacked classes: legend above the axes, the same top margin in the three panels.
F7 = Frame(W_ROW3, 2.15, left=0.50, bottom=0.40, top=0.66)
F11 = Frame(W_ROW3, 2.15, left=0.50, bottom=0.40, top=0.66)


def fig07(data, out, png):
    z = load(data, "size")
    x, R = z["n_q"], z["R"]
    for g, p in zip(GRADINGS, "abc"):
        parts = z[f"classes_{g}"] / R[:, None]
        fig, ax = F7.new()
        bottom = np.zeros(x.size)
        for j, (col, name) in enumerate(zip(class_colours(g), class_names(g))):
            ax.bar(x, parts[:, j], bottom=bottom, width=0.66, color=col, lw=0, label=name)
            bottom += parts[:, j]
        ax.set_xticks(x)
        ax.set_xlim(0.4, 4.6)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel(r"number of qubits $n_q$")
        ax.set_ylabel(rf"$p_{g} = C_{g}/R$")
        class_legend(ax, g)
        save(fig, f"fig07{p}_size_profile_{g}", out, png)


def fig11(data, out, png):
    z = load(data, "dt_sweep")
    dt = z["dt_classes"]
    for g, p in zip(GRADINGS, "abc"):
        parts = z[f"classes_{g}"]
        fig, ax = F11.new()
        e = edges(dt)
        left, width = e[:-1] * 1.04, (e[1:] - e[:-1]) * 0.92
        bottom = np.zeros(dt.size)
        for j, (col, name) in enumerate(zip(class_colours(g), class_names(g))):
            ax.bar(left, parts[:, j], width=width, bottom=bottom, align="edge", color=col, linewidth=0, label=name)
            bottom += parts[:, j]
        style.log_axis(ax, "x")
        style.plain_ticks(ax.xaxis, [0.1, 0.3, 1, 3, 10])
        ax.set_xlim(e[0], e[-1])
        ax.set_ylim(0, 265)
        ax.set_yticks(np.arange(0, 251, 50))
        ax.set_xlabel(DT_NAME)
        ax.set_ylabel(rf"capacity $C_{g}$")
        class_legend(ax, g)
        save(fig, f"fig11{p}_budget_{g}", out, png)


# =================================================================== Fig. 8

F8 = Frame(W_ROW3, 1.99, left=0.50, bottom=0.40)


def fig08(data, out, png):
    z = load(data, "reference")
    m, R = z["m"], int(z["R"])
    for g, p in zip(GRADINGS, "abc"):
        k, full = profile(z[f"C_{g}"], g)
        full = full / R
        obs = np.stack([profile(z[f"C_O_{g}"][i], g)[1] / m[i] for i in range(len(ORDERS))])
        fig, ax = F8.new()
        ax.plot(k, full, color=style.INK, ls=(0, (4, 2)), lw=1.0, label=f"full state ({R})")
        for i, (r, col) in enumerate(zip(ORDERS, style.ramp(style.GRADING_COLOUR[g], 4))):
            ax.plot(k, obs[i], color=col, marker="o", ms=1.8, lw=1.1, label=rf"$r={r}$ ({int(m[i])})")
        k_axis(ax, g)
        top = max(float(full.max()), float(obs.max()))
        ax.set_ylim(0, (1.45 if g == "J" else 1.08) * top)     # (a): the legend sits above the peak
        ax.set_ylabel(rf"$C_{{{g},O}}/m$")
        ax.legend(loc="upper right", title=r"order $r$ ($m$)", fontsize=style.LEGEND_SMALL_PT,
                  title_fontsize=style.LEGEND_SMALL_PT, borderaxespad=0.1, handlelength=1.4, labelspacing=0.2)
        save(fig, f"fig08{p}_observables_{g}", out, png)


# =================================================================== Fig. 9

F9 = Frame(W_COL, 2.90, left=0.50, bottom=0.40, top=0.48)


def fig09(data, out, png):
    z = load(data, "shot_noise")
    gam, r_xi, shots, R = z["gamma"], z["R_Xi"], z["shots"], z["R"]
    fig, ax = F9.new()
    greys = [str(v) for v in np.linspace(0.70, 0.12, len(shots))]
    for j, (sh, col) in enumerate(zip(shots, greys)):
        ax.plot(gam, r_xi[:, j], color=col, lw=1.2, label=rf"${N_SHOTS}=10^{{{int(round(np.log10(sh)))}}}$")
    ax.plot(gam, R, color=style.INK, ls=(0, (4, 2)), lw=1.0, label=r"noiseless $R$")
    style.log_axis(ax, "x")
    ax.set_xlim(gam.min() / 1.3, gam.max() * 1.3)
    ax.set_ylim(0, 275)
    ax.set_xlabel(r"dissipation rate $\gamma$")
    ax.set_ylabel(r"$R_\Xi$")
    legend_above(ax, *ax.get_legend_handles_labels(), ncol=3, columnspacing=1.0, handlelength=1.4)
    save(fig, "fig09_RXi_vs_gamma", out, png)


# =================================================================== Fig. 10

F10 = Frame(W_ROW3, 1.99, left=0.47, bottom=0.40)


def fig10(data, out, png):
    z = load(data, "reference")
    o = ORDERS.index(ORDER_SPLIT)
    for g, p in zip(GRADINGS, "abc"):
        k, full = profile(z[f"C_{g}"], g)
        obs = profile(z[f"C_O_{g}"][o], g)[1]
        res = profile(z[f"C_Xi_{g}"], g)[1]
        sc = style.split_colours(g)
        parts = (("resolved", res), ("unresolved", obs - res), ("unobserved", full - obs))
        fig, ax = F10.new()
        bottom = np.zeros(k.size)
        for name, v in parts:
            ax.bar(k, v, bottom=bottom, width=0.84, color=sc[name], lw=0.3, edgecolor="white", label=name)
            bottom += v
        k_axis(ax, g)
        ax.set_ylim(0, 1.08 * full.max())
        ax.set_ylabel(rf"capacity $C_{g}$")
        ax.legend(loc="upper right", handlelength=1.0)
        save(fig, f"fig10{p}_split_{g}", out, png)


# =================================================================== Fig. 13

F13 = Frame(W_ROW3, 1.94, left=0.50, bottom=0.40)


def fig13(data, out, png):
    z = load(data, "topology")
    topos = [str(t) for t in z["topologies"]]
    for g, p in zip(GRADINGS, "abc"):
        fig, ax = F13.new()
        top = 0.0
        for i, t in enumerate(topos):
            k, c = profile(z[f"C_{g}"][i], g)
            top = max(top, float(c.max()))
            ax.plot(k, c, color=style.at_lightness(style.GRADING_COLOUR[g], TOPO_L[t]), ls=TOPO_LS[t], lw=1.1,
                    marker=TOPO_MARKER[t], ms=1.8 if g == "J" else 2.6, label=TOPO_NAME[t])
        k_axis(ax, g)
        ax.set_xlim(0.3 if g != "J" else 0, KPLOT[g] + 0.7)
        ax.set_ylim(0, 1.08 * top)
        ax.set_ylabel(rf"capacity $C_{g}$")
        if g == "J":        # colour-neutral: line style and marker identify the topology in every panel
            h = [Line2D([], [], color=style.INK, ls=TOPO_LS[t], lw=1.1, marker=TOPO_MARKER[t], ms=2.6,
                        label=TOPO_NAME[t]) for t in topos]
            ax.legend(handles=h, loc="upper right", handlelength=2.2)
        save(fig, f"fig13{p}_topology_{g}", out, png)


# =================================================================== Fig. 14

F14 = Frame(W_FIG14, 2.50, left=0.50, bottom=0.40)


def fig14(data, out, png):
    z = load(data, "state_reset")
    for i, (enc, p, name) in enumerate((("mixed", "a", "fig14a_reset_mixed"), ("pure", "b", "fig14b_reset_pure"))):
        assert str(z["encodings"][i]) == enc
        cs, cd, R = leading(z["C_S"][i]), leading(z["C_D"][i]), int(z["R"][i])
        if enc == "mixed":      # every sector up to the last non-negligible one
            n = min(cs.size, cd.size)
            stop = int(np.max(np.nonzero(np.maximum(cs[:n], cd[:n]) > 1e-9 * R)[0])) + 1
        else:                   # until both cumulative sums reach 99 % of R, plus one
            stop = max(int(np.searchsorted(np.cumsum(cs), 0.99 * R)),
                       int(np.searchsorted(np.cumsum(cd), 0.99 * R))) + 1
        k = np.arange(1, stop + 1)
        fig, ax = F14.new()
        ax.bar(k - 0.21, cs[:stop], width=0.4, color=style.MULTITIME, lw=0, label=r"$C_S$")
        ax.bar(k + 0.21, cd[:stop], width=0.4, color=style.DEGREE, lw=0, label=r"$C_D$")
        ax.set_xlim(0.3, stop + 0.7)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel(r"$k$ ($S$ or $D$)")
        ax.set_ylabel(r"capacity $C_k$")
        ax.legend(loc="upper right")
        save(fig, name, out, png)


FIGURES = {2: fig02, 3: fig03, 4: fig04, 5: fig05, 6: fig06, 7: fig07, 8: fig08, 9: fig09, 10: fig10,
           11: fig11, 13: fig13, 14: fig14}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", type=int, nargs="*", help="figure numbers (default: all)")
    ap.add_argument("--data", type=Path, default=ROOT / "data", help="folder of the .npz data files")
    ap.add_argument("--out", type=Path, default=ROOT / "figures", help="folder of the PDFs")
    ap.add_argument("--png", type=Path, default=None, help=f"folder of PNG previews at {PNG_DPI} dpi")
    a = ap.parse_args()
    mpl.use("pdf")
    for n in a.only or FIGURES:
        FIGURES[n](a.data, a.out, a.png)
    print(f"figures {', '.join(map(str, a.only or FIGURES))} -> {a.out}" + (f"; PNG in {a.png}" if a.png else ""))


if __name__ == "__main__":
    main()
