"""Figures 1-3 of the paper, drawn from the CSV files written by experiments.py.

Run ``python scripts/make_figures.py results/tables data``.
"""
from __future__ import annotations

import pathlib
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

WIDTH = 6.3          # inches; with the tight bounding box the saved width is about 6.5 in,
                     # the text width of the INFORMS manuscript template
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
COLORS = ["#1b6ca8", "#d1495b", "#2e933c", "#8f5bb5", "#e08e0b", "#4d4d4d", "#00a6a6", "#a0522d"]


def style():
    """Plain matplotlib settings equivalent to those used for the paper."""
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
        "xtick.direction": "out", "ytick.direction": "out",
    })


def short(pol):
    """Policy label without tuned parameters, e.g. 1bit-P(T=37.3) -> 1bit-P."""
    return re.sub(r"\(T=[^)]*\)", "", pol)


def fig_accuracy_runtime(res, path):
    acc = pd.read_csv(res / "e4_accuracy.csv")
    rt = pd.read_csv(res / "e4_runtime.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout="constrained")
    ax = axes[0]
    for i, (pol, g) in enumerate(acc.groupby("policy", sort=False)):
        g = g.sort_values("atoms")
        ax.loglog(g["atoms"], np.maximum(g["rel_err"].abs(), 1e-12), marker=MARKERS[i], color=COLORS[i],
                  ms=4, lw=1, label=pol)
    ax.set_xticks([1.5e5, 2e5, 3e5, 5e5, 1e6])
    ax.set_xticklabels(["150k", "200k", "300k", "500k", "1M"])
    ax.minorticks_off()
    ax.set_xlabel("Atoms in the discretised population")
    ax.set_ylabel("Relative error of mean response time")
    ax.legend(loc="upper right", ncols=1, handlelength=1.5)
    ax.grid(True, which="major", lw=0.3, alpha=0.4)
    ax = axes[1]
    for i, (pol, g) in enumerate(rt.groupby("policy", sort=False)):
        g = g.sort_values("atoms")
        ax.loglog(g["atoms"], g["seconds"], marker=MARKERS[i], color=COLORS[i], ms=4, lw=1, label=pol)
    n = np.array([1e3, 1e6])
    base = rt[rt["atoms"] == rt["atoms"].max()]["seconds"].median()
    ax.loglog(n, base * (n * np.log(n)) / (1e6 * np.log(1e6)), ls="--", color="#6B6B6B", lw=0.8,
              label=r"$\propto N\log N$")
    ax.set_xlabel("Atoms in the empirical population")
    ax.set_ylabel("Seconds per evaluation")
    ax.legend(loc="upper left", handlelength=1.5)
    ax.grid(True, which="major", lw=0.3, alpha=0.4)
    fig.savefig(path)
    return fig


ATLAS_ORDER = ["Exponential(1)", "Exponential", "Uniform", "Gamma", "LogNormal", "LogLinear"]
ATLAS_LABEL = {"Exponential(1)": "Exponential, mean x", "Exponential": "Exponential, fitted",
               "Uniform": "Uniform, fitted", "Gamma": "Gamma, fitted", "LogNormal": "Lognormal, fitted",
               "LogLinear": "Log-linear, fitted"}


def fig_atlas(res, data, path, load=0.9):
    """Errors of the cross-fitted models (mean over the two folds), raw thresholds."""
    a = pd.read_csv(res / "e5_atlas.csv")
    a = a[np.isclose(a["load"], load) & (a["model"] != "empirical") & (a["thr"] == "raw")
          & (a["fit"] == "cross")]
    a = a.assign(policy=a["policy"].map(short))          # thresholds differ between folds
    a = a.groupby(["dataset", "predictor", "model", "policy"], sort=False, as_index=False)["rel_err"].mean()
    pairs = pd.read_csv(data / "llm_pairs_sharegpt.csv")
    fig = plt.figure(figsize=(WIDTH, 2.9), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.15])
    ax = fig.add_subplot(gs[0])
    lx, ly = np.log10(pairs["size_tokens"]), np.log10(pairs["pred_text"])
    hb = ax.hexbin(lx, ly, gridsize=40, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    lim = [min(lx.min(), ly.min()), max(lx.max(), ly.max())]
    ax.plot(lim, lim, color="#d1495b", lw=1, label="prediction = size")
    b, c = np.polyfit(lx, ly, 1)
    xx = np.linspace(*lim, 10)
    ax.plot(xx, c + b * xx, color="#1b6ca8", lw=1, ls="--", label="least-squares line")
    ax.set_xlabel(r"Output tokens, $\log_{10}$")
    ax.set_ylabel(r"Predicted tokens, $\log_{10}$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=7, handlelength=1.5,
              borderaxespad=0.2)
    cb = fig.colorbar(hb, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("Jobs per cell", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    for k, (ds, title) in enumerate([("sharegpt", "ShareGPT"), ("alpaca", "Alpaca")]):
        ax = fig.add_subplot(gs[k + 1])
        g = a[(a["dataset"] == ds) & (a["predictor"] == "text")]
        pols = list(dict.fromkeys(g["policy"]))
        for i, pol in enumerate(pols):
            gg = g[g["policy"] == pol].set_index("model").reindex(ATLAS_ORDER)
            yy = np.arange(len(ATLAS_ORDER)) + (i - (len(pols) - 1) / 2) * 0.08
            ax.scatter(100 * gg["rel_err"], yy, marker=MARKERS[i % 8], s=12, color=COLORS[i % 8],
                       label=short(pol), zorder=3, linewidths=0)
        ax.axvline(0, color="#6B6B6B", lw=0.8, zorder=1)
        ax.set_yticks(np.arange(len(ATLAS_ORDER)))
        ax.set_yticklabels([ATLAS_LABEL[m] for m in ATLAS_ORDER] if k == 0 else [])
        ax.invert_yaxis()
        ax.set_xlabel("Relative error (%)")
        ax.set_title(title, loc="left")
        ax.grid(True, axis="x", lw=0.3, alpha=0.4)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([-10, 0, 10, 50])
        ax.set_xticklabels(["\u221210", "0", "10", "50"])
        ax.minorticks_off()
    handles, labels = fig.axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=7, handletextpad=0.2)
    fig.savefig(path)
    return fig


def fig_case(res, path):
    c = pd.read_csv(res / "e6_case_study.csv")
    loads = sorted(c["load"].unique())
    fig, axes = plt.subplots(1, len(loads), figsize=(WIDTH, 2.6), layout="constrained", sharey=True)
    for k, (ax, rho) in enumerate(zip(np.atleast_1d(axes), loads)):
        g = c[np.isclose(c["load"], rho) & ~c["policy"].str.startswith("LimPre(C=1")].reset_index(drop=True)
        x = np.arange(len(g))
        ax.errorbar(x - 0.15, g["poisson_sim"] / g["predq"], yerr=g["poisson_hw95"] / g["predq"],
                    fmt="o", ms=3.5, color="#1b6ca8", lw=0.8, capsize=0, label="Poisson arrivals (40 replications)")
        ax.errorbar(x + 0.15, g["trace_sim"] / g["predq"], yerr=g["trace_hw95"] / g["predq"],
                    fmt="s", ms=3.5, color="#d1495b", lw=0.8, capsize=0, label="Azure arrivals (40 trace replays)")
        ax.axhline(1.0, color="#6B6B6B", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([short(p).replace("LimPre(C=", "LP(") for p in g["policy"]],
                           rotation=60, ha="right", fontsize=7)
        ax.set_title(rf"Load $\rho={rho:g}$", loc="left")
        ax.set_yscale("log")
        ax.set_yticks([1, 2, 5, 10, 20, 50])
        ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        if k == 0:
            ax.set_ylabel("Mean response time / PredQ value")
        ax.grid(True, axis="y", lw=0.3, alpha=0.4)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=8)
    fig.savefig(path)
    return fig


def main(res, data, figdir=None):
    """Draw Figures 1-3 from the CSV files in ``res`` (results/tables) into
    ``figdir`` (default: results/figures, next to ``res``)."""
    res, data = pathlib.Path(res), pathlib.Path(data)
    figdir = pathlib.Path(figdir) if figdir else res.parent / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    style()
    plt.close(fig_accuracy_runtime(res, figdir / "fig_accuracy_runtime.pdf"))
    plt.close(fig_atlas(res, data, figdir / "fig_atlas.pdf"))
    plt.close(fig_case(res, figdir / "fig_case_study.pdf"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
