# Redundancy-triggered relocation (RTR)

This repository holds the code and the raw results of the paper *Redundancy-Triggered Relocation:
Decentralized Coordination of Local Searchers for Static and Dynamic Multimodal Optimization*
(D. Palma), which has been accepted for publication in *Evolutionary Intelligence* (2026).

RTR coordinates a team of local searchers with a single rule, under which a searcher that perceives a
fitter teammate within an exclusion radius is considered redundant and restarts elsewhere. Each
searcher perceives only the teammates within its own radius, so that redundancy is judged at a small
scale without a radius tuned to the problem, and the team needs neither clustering nor a central
controller.

## Contents

| path | what |
|---|---|
| `src/aumo/algorithms/peak_hopping.py` | RTR and every variant and control of the paper (the package keeps its historical name, `aumo`) |
| `src/aumo/algorithms/{cma_workers,mqso,hmso,dmmop_baselines,hillvallea}.py` | the CMA-ES searchers and the baselines |
| `src/aumo/problems/{dmmop,cec2013,moving_peaks}.py` | Python ports of the CEC 2022 dynamic multimodal suite, the CEC 2013 niching suite and Moving Peaks |
| `scripts/` | the experiment runners, whose docstrings state the criteria fixed before their runs, and the scripts that score the criteria and draw the figures |
| `artifacts/*/runs.csv` | the raw per-run results of every experiment in the paper |
| `third_party/hillvallea/` | a build script for HillVallEA, which is fetched from its authors under GPL-3.0 (see NOTICE.md) |

The experiments of the paper were run in stages, and each stage registered its criteria in the
runner's docstring before any of its runs. The confirmation on the CEC 2022 suite, Moving Peaks and
CEC 2013 came first, followed by the component ablation and its follow-up, and then by the
experiments asked for in peer review. The last review round (`scripts/review4.py`) adds independent
searchers with random restarts, a sweep of the exclusion radius together with the bound of
Proposition 1 at every radius, and the recovery of the optima over each environment under changes of
different magnitude and frequency.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
sh scripts/fetch_data.sh        # benchmark data from the organisers' repositories (not redistributed)
pytest -q tests
```

[REPRODUCE.md](REPRODUCE.md) lists every experiment with its command, its output folder and its cost,
and it explains how to score the criteria and regenerate the tables and figures from the raw results
without running any experiment again.

## Licence and citation

The code is released under the MIT licence ([LICENSE](LICENSE)), with the exception of the files under
`third_party/hillvallea/`, which are under GPL-3.0, and the benchmark data keep the licences of their
owners. If you use this code, please cite the paper ([CITATION.cff](CITATION.cff)).
