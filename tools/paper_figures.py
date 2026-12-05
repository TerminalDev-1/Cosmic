"""Figures for paper/cosmic.tex (run where matplotlib is installed, i.e. gpupc).

Usage: python paper_figures.py <stats_nobalance.csv> <stats_fixed.csv> <old_stage1.log> <fixed_stage1.log> <outdir>

fig_routing.pdf: per-step training loss and the largest per-expert token count, without vs with the routing fix
                 (first N steps, N = the shorter of the two runs, capped at 120).
fig_stage1.pdf:  validation BPC over wall-clock minutes for the original Stage 1 and the fixed rerun.
"""
import csv
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "serif"})
OLD, NEW = "#b5453a", "#2f6db3"


def load_stats(p):
    rows = [r for r in csv.DictReader(open(p, newline="")) if int(r["step"]) > 0]
    return ([int(r["step"]) for r in rows], [float(r["loss_bits"]) for r in rows],
            [int(r["cnt_max"]) for r in rows], [int(r["cnt_min"]) for r in rows])


def load_val(p):
    pat = re.compile(r"\] t=\s*([\d.]+)m \|.*?val_BPC=([\d.]+)")
    t, v = [], []
    for line in open(p, encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if m:
            t.append(float(m.group(1))); v.append(float(m.group(2)))
    return t, v


def main():
    nob, fix, old_log, new_log, out = sys.argv[1:6]
    a, b = load_stats(nob), load_stats(fix)
    n = min(len(a[0]), len(b[0]), 120)

    fig, ax = plt.subplots(2, 2, figsize=(7.0, 3.9), sharex="col")
    for col, (s, title, c) in enumerate([(a, "without routing fix", OLD), (b, "with routing fix", NEW)]):
        st, loss, cmax, cmin = (x[:n] for x in s)
        ax[0][col].plot(st, loss, color=c, lw=1.2)
        ax[0][col].set_title(title, fontsize=9)
        ax[0][col].set_ylim(0, 14)
        ax[1][col].plot(st, cmax, color=c, lw=1.2, label="busiest expert")
        ax[1][col].plot(st, cmin, color="0.15", lw=1.2, ls="--", label="quietest expert")
        ax[1][col].axhline(16384 / 14, color="0.5", lw=0.8, ls=":", label="balanced (1,170)")
        ax[1][col].set_ylim(0, 8500)
        ax[1][col].set_xlabel("optimizer step")
    ax[0][0].set_ylabel("train loss (bits/token)")
    ax[1][0].set_ylabel("tokens per expert")
    ax[1][1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_routing.pdf")
    fig.savefig(f"{out}/fig_routing.png", dpi=160)

    fig, axs = plt.subplots(1, 1, figsize=(7.0, 2.8))
    for p, lab, c in [(old_log, "original Stage 1", OLD), (new_log, "with spike fixes", NEW)]:
        t, v = load_val(p)
        axs.plot(t, v, color=c, lw=1.3, label=lab)
    axs.set_yscale("log")
    ticks = [0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]
    axs.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    axs.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{x:g}" for x in ticks]))
    axs.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axs.set_xlabel("training time (minutes)")
    axs.set_ylabel("validation BPC (log scale)")
    axs.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out}/fig_stage1.pdf")
    fig.savefig(f"{out}/fig_stage1.png", dpi=160)
    print("ok", n)


if __name__ == "__main__":
    main()
