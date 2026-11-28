"""Figures and per-problem tables for the fourth review round (artifacts/review4_2026_11_22).

Writes figures/exclusion_sweep.pdf, figures/recovery.pdf and the LaTeX table bodies
artifacts/review4_2026_11_22/tab_{restart,sweep,bounds,recovery}.tex for Online Resource 1.
Usage: PYTHONPATH=src:scripts python scripts/figure_review4.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ablation_dmmop import ABLATION_SEEDS
from ablation_review2 import compare
from paper_figures import NOHOP, OTHER, OURS
from review4 import ABLATION, BINS, CONFIRM, mw_holm, per_problem

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "review4_2026_11_22"
FIG = ROOT / "figures"
MULTS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
CEC_MULTS = (0.125, 0.25, 0.5, 1.0, 2.0)
CONFIGS = [[(1, 0.5), (1, 1.0), (1, 2.0), (9, 1.0)],
           [(5, 0.5), (5, 1.0), (5, 2.0), (11, 1.0)],
           [(10, 0.5), (10, 1.0), (10, 2.0), (17, 1.0)]]
LABEL = {9: "P9 (C1), 1$\\times$", 11: "P11 (C3), 1$\\times$", 17: "P17 (10-D), 1$\\times$"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#606060", "axes.labelcolor": "#303030", "xtick.color": "#505050",
                     "ytick.color": "#505050"})


def load():
    runs = pd.read_csv(OUT / "runs.csv")
    conf = pd.read_csv(ROOT / CONFIRM)
    conf = conf[(conf.suite == "dmmop") & conf.seed.isin(ABLATION_SEEDS)].assign(problem=lambda d: d.instance.astype(int))
    abl = pd.read_csv(ROOT / ABLATION)
    c13 = pd.read_csv(ROOT / "artifacts/confirm_cec2013_2026_10_10/runs.csv").rename(columns={"pr_0.0001": "pr_1e-4"})
    return runs, conf, abl, c13


def sweep_data(runs, conf, abl):
    dm = runs[runs.group == "dmmop"]
    data = {}
    for m in MULTS:
        if m == 1.0:
            data[m] = {"rtr": per_problem(conf[conf.method == "ours_cma"]), "global": per_problem(abl[abl.variant == "full_vision"])}
        else:
            data[m] = {k: per_problem(dm[dm.variant == f"{k}_x{m:g}"]) for k in ("rtr", "global")}
    return data


def fig_sweep(runs, data, c13) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    styles = {"rtr": dict(color=OURS, marker="o", ls="-", label="RTR"),
              "global": dict(color=OTHER, marker="s", ls="--", label="global exclusion")}
    ax = axes[0]
    for k, st in styles.items():
        ax.plot(MULTS, [np.mean([np.mean(v) for v in data[m][k].values()]) for m in MULTS], lw=1.6, ms=4.5, **st)
    ax.set_title("(a) CEC 2022, mean of 24 problems", fontsize=8, loc="left")
    cec = runs[runs.group == "cec2013"]
    for ax, f, title in ((axes[1], 6, "(b) CEC 2013 F6 (2-D, 18 optima)"), (axes[2], 8, "(c) CEC 2013 F8 (3-D, 81 optima)")):
        for k, st in styles.items():
            ys = []
            for m in CEC_MULTS:
                if m == 1.0 and k == "rtr":
                    ys.append(c13[(c13.method == "ours") & (c13.problem == f)]["pr_1e-4"].mean())
                else:
                    ys.append(cec[(cec.variant == f"{k}_x{m:g}") & (cec.problem == f)]["pr_1e-4"].mean())
            ax.plot(CEC_MULTS, ys, lw=1.6, ms=4.5, **st)
        ax.set_title(title, fontsize=8, loc="left")
    for ax, ms in zip(axes, (MULTS, CEC_MULTS, CEC_MULTS)):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ms, ["1/8", "1/4", "1/2", "1", "2", "4"][:len(ms)])
        ax.set_xlabel("multiple of the default radius")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", color="#e4e4e4", lw=0.6)
    axes[0].set_ylabel("peak ratio, accuracy $10^{-4}$")
    axes[0].legend(frameon=False, loc="lower left", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "exclusion_sweep.pdf")
    plt.close(fig)


def curves():
    rows = [json.loads(line) for line in open(OUT / "curves.jsonl")]
    out = {}
    for r in rows:
        out.setdefault((r["variant"], r["problem"], r["freq"]), []).append(json.loads(r["curve"]))
    return {k: np.array(v) for k, v in out.items()}


def fig_recovery(cv) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.2), sharex=True, sharey=True, layout="constrained")
    x = np.arange(1, BINS + 1) / BINS
    styles = [("rtr", dict(color=OURS, ls="-", lw=1.6, label="RTR")),
              ("stay", dict(color=NOHOP, ls="-", lw=1.6, label="no relocation")),
              ("indep_restart_keep", dict(color=OTHER, ls="--", lw=1.3, label="independent restarts, kept points"))]
    for i, row in enumerate(CONFIGS):
        for j, (p, f) in enumerate(row):
            ax = axes[i, j]
            for v, st in styles:
                c = cv[(v, p, f)]
                mean = c.mean(axis=0)
                half = 1.96 * c.std(axis=0, ddof=1) / np.sqrt(len(c))
                ax.fill_between(x, mean - half, mean + half, color=st["color"], alpha=0.15, lw=0)
                ax.plot(x, mean, **st)
            ax.axvline(0.5, color="#c8c8c8", lw=0.6, zorder=0)
            title = LABEL[p] if j == 3 else f"P{p}{' (C2)' if p == 10 else ''}, {f:g}$\\times$"
            ax.set_title(title, fontsize=7.5, loc="left")
            ax.set_ylim(0, 1.0)
            ax.grid(axis="y", color="#e4e4e4", lw=0.6)
    for ax in axes[-1]:
        ax.set_xlabel("fraction of the environment")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of optima found")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, loc="outside upper center", ncol=3, fontsize=7.5)
    fig.savefig(FIG / "recovery.pdf")
    plt.close(fig)


def verdict_mark(p, better, worse) -> str:
    return "+" if p in better else ("$-$" if p in worse else "=")


def tables(runs, conf, data) -> None:
    dm = runs[runs.group == "dmmop"]
    rtr, stay = per_problem(conf[conf.method == "ours_cma"]), per_problem(conf[conf.method == "cma_stay"])
    ctrl = {v: per_problem(dm[dm.variant == v]) for v in ("indep_restart", "indep_restart_keep")}
    dec = {v: compare(rtr, d) for v, d in ctrl.items()}
    lines = []
    for p in range(1, 25):
        cells = [f"{np.mean(rtr[p]):.3f}", f"{np.mean(stay[p]):.3f}"]
        for v in ctrl:
            cells.append(f"{np.mean(ctrl[v][p]):.3f} & {verdict_mark(p, *dec[v])}")
        lines.append(f"    P{p:<5d} & " + " & ".join(cells) + r" \\")
    mean = lambda d: np.mean([np.mean(v) for v in d.values()])
    lines.append(r"    \midrule")
    lines.append(f"    mean    & {mean(rtr):.3f} & {mean(stay):.3f} & {mean(ctrl['indep_restart']):.3f} & & {mean(ctrl['indep_restart_keep']):.3f} & \\\\")
    (OUT / "tab_restart.tex").write_text("\n".join(lines) + "\n")

    lines = []
    for p in range(1, 25):
        cells = [f"{np.mean(data[m][k][p]):.3f}" for k in ("rtr", "global") for m in MULTS]
        lines.append(f"    P{p:<5d} & " + " & ".join(cells) + r" \\")
    lines.append(r"    \midrule")
    lines.append("    mean    & " + " & ".join(f"{np.mean([np.mean(v) for v in data[m][k].values()]):.3f}" for k in ("rtr", "global") for m in MULTS) + r" \\")
    (OUT / "tab_sweep.tex").write_text("\n".join(lines) + "\n")

    bnd = pd.read_csv(OUT / "bounds.csv")
    lines = [f"    P{int(r.problem):<5d} & {r.min_gap_median:.2f} & " + " & ".join(f"{r[f'bound_x{m:g}']:.3f}" for m in MULTS) + r" \\"
             for _, r in bnd.iterrows()]
    (OUT / "tab_bounds.tex").write_text("\n".join(lines) + "\n")

    tr = runs[runs.group == "track"]
    lines = []
    for row in ([(9, 1.0), (10, 1.0), (11, 1.0), (17, 1.0)], [(1, 0.5), (1, 1.0), (1, 2.0)], [(5, 0.5), (5, 1.0), (5, 2.0)], [(10, 0.5), (10, 2.0)]):
        for p, f in row:
            sel = lambda v: tr[(tr.variant == v) & (tr.problem == p) & (tr.freq == f)].sort_values("seed")
            v50 = mw_holm([(sel("rtr")["f50"].tolist(), sel("stay")["f50"].tolist())])[0]
            cells = [f"{sel(v)[c].mean():.3f}" for c in ("f50", "f100") for v in ("rtr", "stay")]
            cells += [f"{sel(v)['f100'].mean():.3f}" for v in ("restart_keep", "indep_restart_keep")]
            cells += [f"{sel(v)['t50'].mean():.2f}" for v in ("rtr", "stay")]
            lines.append(f"    P{p} & {f:g} & " + " & ".join(cells) + r" \\")
    (OUT / "tab_recovery.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    FIG.mkdir(exist_ok=True)
    runs, conf, abl, c13 = load()
    data = sweep_data(runs, conf, abl)
    fig_sweep(runs, data, c13)
    fig_recovery(curves())
    tables(runs, conf, data)
    print("wrote exclusion_sweep.pdf, recovery.pdf and tab_*.tex")


if __name__ == "__main__":
    main()
