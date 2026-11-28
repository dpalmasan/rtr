"""Fourth review round: the Evolutionary Intelligence reviews (registered 2026-11-22, before any run
beyond smoke tests on P1 and P5 with seed 1). Post hoc with respect to the confirmation, and reported as such.

Three groups, all on the CEC 2022 suite (our instance draw, dynamics seed 0, the draw of the earlier
controls) unless stated, seeds 1-10, statistics as in scripts/ablation_review2.py (two-sided Mann-Whitney
on per-run values, Holm, direction from the rank shift). RTR is the evaluated configuration (BASE of
scripts/ablation_dmmop.py); its runs and those of the searchers without relocation come from
artifacts/confirm_final_2026_10_09 (same seeds) unless a group reruns them.

U  Independent local searchers with random restarts (reviewer 1, point 2), same evaluation budget.
   indep_restart       no trigger (policy fixed:stay); a searcher whose CMA-ES converges or stagnates
                       (no improvement for 10 + ceil(30 D / lambda) generations) restarts at ONE uniform
                       random point, using no information about teammates.
   indep_restart_keep  the same, but every point a searcher leaves stays a reported solution until the
                       next change (so the control does not forget the optima it found).
   Rule U: for each of the two, RTR is significantly better on >= 12/24 problems and worse on <= 2.
   Reported, not criteria: comparison with restart_far / restart_keep of the earlier rounds (farthest-point
   destinations), to show whether teammate information in the destination matters for the control.

E  Exclusion radius (reviewer 1, point 3). Multipliers m in {0.125, 0.25, 0.5, 2, 4} of the default radius
   (m = 1 is ours_cma and full_vision of artifacts/dmmop_ablation_2026_10_10, same seeds), for RTR
   (rtr_x{m}) and for global exclusion, i.e. full perception (global_x{m}). The packing bound of
   Proposition 1 at every multiplier is computed from the geometry alone with --bounds and committed
   before the runs (bounds.csv).
   E1 (Prop. 1): for every m and problem, global_x{m}'s mean peak ratio at 1e-3 is <= bound + 0.01.
   E2: on P2, P3, P18, P19 (the problems where the bound is reached at m = 1), global exclusion reaches a
       mean peak ratio at 1e-3 >= 0.95 at every m whose bound is 1.
   E3: the range (max - min) of the 24-problem mean at 1e-4 over the six multipliers is smaller for RTR than
       for global exclusion.
   E4: at m = 2 and at m = 4, RTR is significantly better than global exclusion at the same m on >= 8/24
       problems and worse on <= 2.
   E5: RTR's 24-problem mean at m = 0.5 and at m = 2 is within 0.03 of its mean at m = 1.
   Close pairs on CEC 2013 (official protocol, archive, seeds 1-50): the Shubert functions F6 (2-D, 18
   optima) and F8 (3-D, 81 optima), whose optima come in close pairs, for RTR and global exclusion at
   m in {0.125, 0.25, 0.5, 1, 2} (RTR at m = 1 from artifacts/confirm_cec2013_2026_10_10).
   E6: on F6, RTR at m = 0.125 has a higher mean peak ratio at 1e-4 than RTR at m = 1.

T  Recovery after a change (reviewer 1, point 4). Instrumented runs record, at 50 checkpoints per
   environment, the share of the current global optima found by the reported solutions (distance 0.05 and
   accuracy 1e-3 / 1e-4, as the suite's measure). Methods: rtr, stay (no relocation), restart_keep (rule K
   of review round 3) and indep_restart_keep. Configurations: change magnitude with F8 in 5-D under C1
   (small step, P9), C2 (large step, P10) and C3 (random, P11); change frequency with P1, P5, P10 at
   0.5x, 1x and 2x the standard 5000 D evaluations per environment; and P17 (10-D cones) at 1x.
   12 configurations. Environments 2-60 are averaged (the first one is the initial search).
   T1: the share found at 1e-4 halfway through the environment is significantly higher for RTR than for
       stay (Holm over the 12 configurations) on >= 8/12 and lower on none.
   T2: on at least 2 of P1, P5, P10, RTR's gain over stay at the end of the environment is larger at 2x
       than at 0.5x the standard frequency.
   T3: RTR's mean time to find half the optima at 1e-4 (fraction of the environment, censored at 1.02)
       is lower than stay's on >= 10/12 configurations.
   Reported, not criteria: the full recovery curves, the restart controls, and the comparison of magnitudes.

Usage:
  PYTHONPATH=src:scripts python scripts/review4.py --out artifacts/review4_2026_11_22 --bounds
  PYTHONPATH=src:scripts python scripts/review4.py --out artifacts/review4_2026_11_22 [--groups U,E,T]
  PYTHONPATH=src:scripts python scripts/review4.py --out artifacts/review4_2026_11_22 --analyze
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd

from ablation_dmmop import ABLATION_SEEDS, BASE
from ablation_review2 import compare, holm
from analysis_exclusion_bound import EPS, default_exclusion, environments, packing

from aumo.algorithms.peak_hopping import run_peak_hopping
from aumo.problems.cec2013 import ACCURACY as CEC_ACCURACY, CEC2013World
from aumo.problems.dmmop import DIMS, DMMOPWorld, FOUND_DISTANCE
from aumo.progress import ProgressBar

MULTS = (0.125, 0.25, 0.5, 2.0, 4.0)
CEC_MULTS = (0.125, 0.25, 0.5, 1.0, 2.0)
CEC_PROBLEMS, CEC_SEEDS = (6, 8), range(1, 51)
GLOBAL = replace(BASE, vision=None, vision_social=False)
STAY = replace(BASE, policy="fixed:stay")
INDEP = replace(STAY, restart_far=True, restart_destination="uniform")
DMMOP_JOBS = {"indep_restart": INDEP, "indep_restart_keep": replace(INDEP, restart_keep=True)}
for _m in MULTS:
    DMMOP_JOBS[f"rtr_x{_m:g}"] = replace(BASE, exclusion_scale=_m)
    DMMOP_JOBS[f"global_x{_m:g}"] = replace(GLOBAL, exclusion_scale=_m)
CEC_BASE = replace(BASE, archive=True)
CEC_JOBS = {}
for _m in CEC_MULTS:
    if _m != 1.0:
        CEC_JOBS[f"rtr_x{_m:g}"] = replace(CEC_BASE, exclusion_scale=_m)
    CEC_JOBS[f"global_x{_m:g}"] = replace(CEC_BASE, vision=None, vision_social=False, exclusion_scale=_m)
TRACK_METHODS = {"rtr": BASE, "stay": STAY, "restart_keep": replace(STAY, restart_far=True, restart_keep=True),
                 "indep_restart_keep": replace(INDEP, restart_keep=True)}
TRACK_CONFIGS = [(9, 1.0), (10, 1.0), (11, 1.0), (17, 1.0)] + [(p, f) for p in (1, 5) for f in (0.5, 1.0, 2.0)] + \
                [(10, 0.5), (10, 2.0)]
BINS = 50
CONFIRM = "artifacts/confirm_final_2026_10_09/runs.csv"
ABLATION = "artifacts/dmmop_ablation_2026_10_10/runs.csv"
FIELDS = ["group", "variant", "problem", "freq", "seed", "pr_1e-3", "pr_1e-4", "pr_1e-5", "f25", "f50", "f100", "auc",
          "t50", "f25_3", "f50_3", "f100_3", "auc_3", "t50_3", "seconds"]


class TrackedDMMOP(DMMOPWorld):
    """DMMOP world that records, at BINS checkpoints per environment, how many current global optima the
    reported solutions have found (distance FOUND_DISTANCE, accuracies 1e-3 and 1e-4). Recording uses
    uncounted evaluations and changes nothing in the run."""

    def __init__(self, problem: int, freq_factor: float) -> None:
        super().__init__(problem)
        self.freq = int(round(self.freq * freq_factor))
        self.budget = self.max_env * self.freq
        self.stride = self.freq // BINS
        assert self.stride * BINS == self.freq
        self.found = np.full((self.max_env, BINS, 2), np.nan)
        self.nopt = np.zeros(self.max_env)

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        before = self.evaluations
        out = super().evaluate(x)
        after = self.evaluations
        if after // self.stride > before // self.stride and self.reporter is not None and after > 0:
            e, b = (after - 1) // self.freq, ((after - 1) % self.freq) // self.stride
            if e == self.env:
                pop = np.atleast_2d(self.reporter())
                fits = self._core(pop)
                for j, eps in enumerate((1e-3, 1e-4)):
                    chosen = pop[(self.of[0] - fits) < eps]
                    n = 0 if not len(chosen) else int(np.sum(
                        np.linalg.norm(self.o[:, None, :] - chosen[None, :, :], axis=2).min(axis=1) < FOUND_DISTANCE))
                    self.found[e, b, j] = n
                self.nopt[e] = len(self.o)
        return out


def run_dmmop(task: tuple) -> dict:
    _, variant, problem, _, seed = task
    started = time.time()
    world = DMMOPWorld(problem)
    run_peak_hopping(world, DMMOP_JOBS[variant], seed)
    found, total = world.peak_counts()
    return {"group": "dmmop", "variant": variant, "problem": problem, "freq": 1.0, "seed": seed,
            "pr_1e-3": found[0] / total, "pr_1e-4": found[1] / total, "pr_1e-5": found[2] / total,
            "seconds": round(time.time() - started, 1)}


def run_cec(task: tuple) -> dict:
    _, variant, problem, _, seed = task
    started = time.time()
    world = CEC2013World(problem)
    run_peak_hopping(world, CEC_JOBS[variant], seed)
    pr = dict(zip(CEC_ACCURACY, world.peak_ratios()))
    return {"group": "cec2013", "variant": variant, "problem": problem, "freq": 1.0, "seed": seed,
            "pr_1e-3": pr[1e-3], "pr_1e-4": pr[1e-4], "pr_1e-5": pr[1e-5], "seconds": round(time.time() - started, 1)}


def run_track(task: tuple) -> dict:
    _, variant, problem, freq, seed = task
    started = time.time()
    world = TrackedDMMOP(problem, freq)
    run_peak_hopping(world, TRACK_METHODS[variant], seed)
    found, total = world.peak_counts()
    row = {"group": "track", "variant": variant, "problem": problem, "freq": freq, "seed": seed,
           "pr_1e-3": found[0] / total, "pr_1e-4": found[1] / total, "pr_1e-5": found[2] / total,
           "seconds": round(time.time() - started, 1)}
    for j, suffix in ((1, ""), (0, "_3")):   # accuracy 1e-4 (the criteria) and 1e-3 (reported)
        share = world.found[1:, :, j] / world.nopt[1:, None]           # environments 2..60
        share = pd.DataFrame(share).ffill(axis=1).fillna(0.0).to_numpy()  # a missed checkpoint keeps the last value
        curve = share.mean(axis=0)
        reach = share >= 0.5
        t50 = np.where(reach.any(axis=1), (reach.argmax(axis=1) + 1) / BINS, 1.02).mean()
        row.update({f"f25{suffix}": curve[BINS // 4 - 1], f"f50{suffix}": curve[BINS // 2 - 1], f"f100{suffix}": curve[-1],
                    f"auc{suffix}": curve.mean(), f"t50{suffix}": t50, f"curve{suffix}": json.dumps([round(float(v), 4) for v in curve])})
    return row


def run(task: tuple) -> dict:
    return {"dmmop": run_dmmop, "cec2013": run_cec, "track": run_track}[task[0]](task)


def tasks_for(groups: set[str]) -> list[tuple]:
    tasks = []
    if "U" in groups:
        tasks += [("dmmop", v, p, 1.0, s) for v in ("indep_restart", "indep_restart_keep") for s in ABLATION_SEEDS for p in range(1, 25)]
    if "E" in groups:
        tasks += [("dmmop", v, p, 1.0, s) for v in DMMOP_JOBS if v.startswith(("rtr_x", "global_x"))
                  for s in ABLATION_SEEDS for p in range(1, 25)]
        tasks += [("cec2013", v, p, 1.0, s) for v in CEC_JOBS for s in CEC_SEEDS for p in CEC_PROBLEMS]
    if "T" in groups:
        tasks += [("track", v, p, f, s) for v in TRACK_METHODS for (p, f) in TRACK_CONFIGS for s in ABLATION_SEEDS]
    return tasks


def bounds(out: str) -> None:
    """Packing bound of Proposition 1 for global exclusion at every multiplier, from the geometry alone."""
    rows = []
    for problem in range(1, 25):
        envs = list(environments(problem, None))
        total = sum(len(o) for o in envs)
        gaps = [np.min(np.linalg.norm(o[:, None] - o[None], axis=2)[np.triu_indices(len(o), 1)]) for o in envs if len(o) > 1]
        row = {"problem": problem, "r_ex": round(default_exclusion(DIMS[problem - 1]), 3), "min_gap_median": round(float(np.median(gaps)), 3)}
        for m in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0):
            r = m * default_exclusion(DIMS[problem - 1])
            row[f"bound_x{m:g}"] = round(sum(packing(o, r - 2 * EPS) for o in envs) / total, 4)
        rows.append(row)
    path = os.path.join(out, "bounds.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"wrote {path}")


def per_problem(frame: pd.DataFrame, column: str = "pr_1e-4", problems=range(1, 25)) -> dict:
    return {p: frame[frame.problem == p].sort_values("seed")[column].tolist() for p in problems}


def mean24(d: dict) -> float:
    return float(np.mean([np.mean(v) for v in d.values()]))


def mw_holm(pairs: list[tuple[list, list]]) -> list[int]:
    """+1 / -1 / 0 per pair: first significantly higher / lower (Holm over the pairs, rank direction)."""
    from scipy.stats import mannwhitneyu
    pv, sign = [], []
    for x, y in pairs:
        x, y = np.asarray(x), np.asarray(y)
        pv.append(1.0 if np.allclose(np.r_[x, y], x[0]) else mannwhitneyu(x, y, alternative="two-sided").pvalue)
        sign.append((np.sum(x[:, None] > y[None]) + 0.5 * np.sum(x[:, None] == y[None])) / (len(x) * len(y)) - 0.5)
    rej = holm(np.array(pv))
    return [int(np.sign(s)) if r else 0 for r, s in zip(rej, sign)]


def analyze(out: str) -> None:
    runs = pd.read_csv(os.path.join(out, "runs.csv"))
    conf = pd.read_csv(CONFIRM)
    conf = conf[(conf.suite == "dmmop") & conf.seed.isin(ABLATION_SEEDS)].assign(problem=lambda d: d.instance.astype(int))
    rtr = conf[conf.method == "ours_cma"]
    stay = conf[conf.method == "cma_stay"]
    abl = pd.read_csv(ABLATION)
    dm = runs[runs.group == "dmmop"]
    report = []
    say = lambda s: (print(s), report.append(s))

    # --- U ---
    ref = per_problem(rtr)
    say(f"RTR mean {mean24(ref):.3f}, no relocation {mean24(per_problem(stay)):.3f} (seeds 1-10, our draw)")
    old = pd.concat([pd.read_csv("artifacts/dmmop_review2_2026_10_12/runs.csv"), pd.read_csv("artifacts/dmmop_review3_2026_10_12/runs.csv")])
    for v in ("indep_restart", "indep_restart_keep"):
        d = per_problem(dm[dm.variant == v])
        if not all(len(x) for x in d.values()):
            continue
        b, w = compare(ref, d)
        vb, vw = compare(d, per_problem(stay))
        say(f"U {v}: mean {mean24(d):.3f}; RTR better on {len(b)} {b}, worse on {len(w)} {w} -> "
            f"{'MET' if len(b) >= 12 and len(w) <= 2 else 'NOT MET'}; vs no relocation better {len(vb)}, worse {len(vw)} {vw}")
        twin = "restart_far" if v == "indep_restart" else "restart_keep"
        t = per_problem(old[old.variant == twin])
        tb, tw = compare(t, d)
        say(f"  farthest-point twin {twin} {mean24(t):.3f}: better on {len(tb)} {tb}, worse on {len(tw)} {tw}")

    # --- E ---
    bnd = pd.read_csv(os.path.join(out, "bounds.csv")).set_index("problem")
    means = {"rtr": {1.0: mean24(ref)}, "global": {1.0: mean24(per_problem(abl[abl.variant == "full_vision"]))}}
    glob1_3 = abl[abl.variant == "full_vision"].groupby("problem")["pr_1e-3"].mean()
    e1_viol, e2_fail = [], []
    sweep_rows = []
    for m in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0):
        if m == 1.0:
            g3 = glob1_3
            r_d, g_d = ref, per_problem(abl[abl.variant == "full_vision"])
        else:
            gr = dm[dm.variant == f"global_x{m:g}"]
            if gr.empty:
                continue
            g3 = gr.groupby("problem")["pr_1e-3"].mean()
            r_d, g_d = per_problem(dm[dm.variant == f"rtr_x{m:g}"]), per_problem(gr)
            means["rtr"][m], means["global"][m] = mean24(r_d), mean24(g_d)
        for p in range(1, 25):
            if g3[p] > bnd.loc[p, f"bound_x{m:g}"] + 0.01:
                e1_viol.append((m, p, round(g3[p], 3), bnd.loc[p, f"bound_x{m:g}"]))
            if p in (2, 3, 18, 19) and bnd.loc[p, f"bound_x{m:g}"] == 1.0 and g3[p] < 0.95:
                e2_fail.append((m, p, round(g3[p], 3)))
            sweep_rows.append({"m": m, "problem": p, "rtr": np.mean(r_d[p]), "global": np.mean(g_d[p]),
                               "bound": bnd.loc[p, f"bound_x{m:g}"], "global_1e-3": g3[p]})
        if m in (2.0, 4.0):
            b, w = compare(r_d, g_d)
            say(f"E4 m={m:g}: RTR {mean24(r_d):.3f} vs global {mean24(g_d):.3f}; RTR better on {len(b)} {b}, worse on {len(w)} {w} -> "
                f"{'holds' if len(b) >= 8 and len(w) <= 2 else 'fails'}")
    pd.DataFrame(sweep_rows).to_csv(os.path.join(out, "sweep_by_problem.csv"), index=False)
    say(f"E1 bound violations (m, problem, PR 1e-3, bound): {e1_viol} -> {'MET' if not e1_viol else 'NOT MET'}")
    say(f"E2 failures on P2/P3/P18/P19 where bound = 1: {e2_fail} -> {'MET' if not e2_fail else 'NOT MET'}")
    for k in means:
        say(f"  {k} means by multiplier: " + ", ".join(f"{m:g}: {v:.3f}" for m, v in sorted(means[k].items())))
    rng_r = max(means["rtr"].values()) - min(means["rtr"].values())
    rng_g = max(means["global"].values()) - min(means["global"].values())
    say(f"E3 range RTR {rng_r:.3f} vs global {rng_g:.3f} -> {'MET' if rng_r < rng_g else 'NOT MET'}")
    if 0.5 in means["rtr"] and 2.0 in means["rtr"]:
        ok = all(abs(means["rtr"][m] - means["rtr"][1.0]) <= 0.03 for m in (0.5, 2.0))
        say(f"E5 RTR at 0.5x {means['rtr'][0.5]:.3f}, 2x {means['rtr'][2.0]:.3f} vs 1x {means['rtr'][1.0]:.3f} -> {'MET' if ok else 'NOT MET'}")
    cec = runs[runs.group == "cec2013"]
    if not cec.empty:
        c13 = pd.read_csv("artifacts/confirm_cec2013_2026_10_10/runs.csv")
        c13 = c13[(c13.method == "ours") & c13.problem.isin(CEC_PROBLEMS)].rename(columns={"pr_0.0001": "pr_1e-4"})
        for p in CEC_PROBLEMS:
            line = [f"F{p}"]
            for m in CEC_MULTS:
                r = c13[c13.problem == p]["pr_1e-4"].mean() if m == 1.0 else cec[(cec.variant == f"rtr_x{m:g}") & (cec.problem == p)]["pr_1e-4"].mean()
                g = cec[(cec.variant == f"global_x{m:g}") & (cec.problem == p)]["pr_1e-4"].mean()
                line.append(f"x{m:g} RTR {r:.3f} global {g:.3f}")
            say("  CEC2013 " + "; ".join(line))
        r0 = cec[(cec.variant == "rtr_x0.125") & (cec.problem == 6)]["pr_1e-4"].mean()
        r1 = c13[c13.problem == 6]["pr_1e-4"].mean()
        say(f"E6 F6 RTR x0.125 {r0:.3f} vs x1 {r1:.3f} -> {'MET' if r0 > r1 else 'NOT MET'}")

    # --- T ---
    tr = runs[runs.group == "track"]
    if not tr.empty:
        rows = []
        for (p, f) in TRACK_CONFIGS:
            sel = lambda v: tr[(tr.variant == v) & (tr.problem == p) & (tr.freq == f)].sort_values("seed")
            rows.append({"problem": p, "freq": f, **{f"{v}_{c}": sel(v)[c].mean() for v in TRACK_METHODS for c in ("f25", "f50", "f100", "t50", "auc")}})
        table = pd.DataFrame(rows)
        table.to_csv(os.path.join(out, "recovery_summary.csv"), index=False)
        pairs = [(tr[(tr.variant == "rtr") & (tr.problem == p) & (tr.freq == f)]["f50"].tolist(),
                  tr[(tr.variant == "stay") & (tr.problem == p) & (tr.freq == f)]["f50"].tolist()) for p, f in TRACK_CONFIGS]
        verdict = mw_holm(pairs)
        say(f"T1 halfway share, RTR vs stay per configuration {list(zip(TRACK_CONFIGS, verdict))}: higher on {verdict.count(1)}, "
            f"lower on {verdict.count(-1)} -> {'MET' if verdict.count(1) >= 8 and verdict.count(-1) == 0 else 'NOT MET'}")
        t2 = []
        for p in (1, 5, 10):
            g = {f: table[(table.problem == p) & (table.freq == f)].iloc[0] for f in (0.5, 2.0)}
            gain = {f: g[f]["rtr_f100"] - g[f]["stay_f100"] for f in g}
            t2.append(gain[2.0] > gain[0.5])
            say(f"  T2 P{p}: gain at 0.5x {gain[0.5]:+.3f}, at 2x {gain[2.0]:+.3f}")
        say(f"T2 -> {'MET' if sum(t2) >= 2 else 'NOT MET'} ({sum(t2)}/3)")
        t3 = int((table.rtr_t50 < table.stay_t50).sum())
        say(f"T3 RTR faster to half the optima on {t3}/12 -> {'MET' if t3 >= 10 else 'NOT MET'}")
        print(table[["problem", "freq"] + [f"{v}_{c}" for c in ("f25", "f50", "f100", "t50") for v in TRACK_METHODS]].round(3).to_string(index=False))
    with open(os.path.join(out, "summary.txt"), "w") as handle:
        handle.write("\n".join(report) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--groups", default="U,E,T")
    parser.add_argument("--bounds", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="P1 and P5 (CEC F6), seed 1, to a separate file")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.bounds:
        bounds(args.out)
        return
    if args.analyze:
        analyze(args.out)
        return
    tasks = tasks_for(set(args.groups.split(",")))
    path = os.path.join(args.out, "smoke.csv" if args.smoke else "runs.csv")
    if args.smoke:
        seen, picked = set(), []
        for t in tasks:
            if t[4] == 1 and t[2] in ((1, 5) if t[0] != "cec2013" else (6,)) and (t[0], t[1]) not in seen:
                seen.add((t[0], t[1]))
                picked.append(t)
        tasks = picked
    done = set()
    if os.path.exists(path):
        with open(path) as handle:
            done = {(r["group"], r["variant"], int(r["problem"]), float(r["freq"]), int(r["seed"])) for r in csv.DictReader(handle)}
    tasks = [t for t in tasks if t not in done]
    new_file = not os.path.exists(path)
    curves = open(os.path.join(args.out, "curves.jsonl" if not args.smoke else "smoke_curves.jsonl"), "a")
    with open(path, "a", newline="") as handle, ProcessPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        bar = ProgressBar(len(tasks), prefix="review4 runs")
        # longest first, so the pool does not end on a straggler
        cost = lambda t: (2.0 if DIMS[t[2] - 1] == 10 else 1.0) * t[3] if t[0] != "cec2013" else 0.3
        for future in as_completed([pool.submit(run, t) for t in sorted(tasks, key=cost, reverse=True)]):
            row = future.result()
            writer.writerow(row)
            handle.flush()
            if "curve" in row:
                curves.write(json.dumps({k: row[k] for k in ("variant", "problem", "freq", "seed", "curve", "curve_3")}) + "\n")
                curves.flush()
            bar.update()
    curves.close()
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
