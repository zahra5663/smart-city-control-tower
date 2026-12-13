# Smart City Delivery Control Tower (CS-370 AI project)

Zahra Saboor (532524) | Zainab Khalid (510899) | Umema Sufyan (529059)

Builds on our OEL (same city, instance id from `oel_instance.py`). Every output prints the stamp line above.

## Setup (Windows cmd)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## One command

```
python run_all.py
```

Takes about 5 minutes. Runs all tasks in order and writes everything into `results/` (reports, CSVs, plots, JSON, traces).
Useful options: `--mock` (offline fake LLM), `--skip=csp,task1` (skip steps).

For the real LLM run set the key first (same Gemini setup as our OEL):

```
set GEMINI_API_KEY=your_key
set GEMINI_MODEL=gemini-3.5-flash-lite
python dispatcher.py
```

Without a key, `run_all.py` uses the mock backend and says so. Mock results are NOT the LLM results.

## Dashboard

```
pip install streamlit
streamlit run dashboard.py
```

Needs `results\task3_cpts.json` (created by `run_all.py`). Tabs: map and routes (replay a simulated day step by step, trails,
risk zones, risk map, rival, closed roads), CSP schedule, risk (change evidence, see P(delay)), rival (Task 1 results), dispatcher
(saved test + live request when `GEMINI_API_KEY` is set). The stamp line is shown on every screen.
Pick day and configuration (C0 / C1 / C2) in the sidebar; a day takes about 10-20 s to simulate.

## Files

| File | Purpose |
|---|---|
| `config.py`, `oel_instance.py` | instance parameters, CMS-ID seeding, stamp (nothing hard-coded: change a parameter there and rerun) |
| `world.py`, `search.py`, `heuristics.py`, `game.py`, `simulator.py` | OEL code reused (world, A*, minimax/alpha-beta, game runner) |
| `planner.py` | wrapper: exact A* over stops, cached costs, risk multipliers, blocked cells |
| `task1_rival.py` | Task 1: rival agent, node counts per depth, weight tuning, 100 games with Wilson 95% CIs, replans |
| `csp.py` | Task 2: CSP fleet scheduling, own backtracking (MRV + forward checking) and min-conflicts |
| `risk.py` | Task 3: Bayesian network (pgmpy exact inference), own rejection sampling, risk-aware route costs |
| `system.py` | Task 4: daily simulation with disruptions, C0 / C1 / C2 comparison over N days |
| `dispatcher.py`, `llm_agent.py` | Task 4: LLM dispatcher with 4 tools, validation layer, 10-request test |
| `dashboard.py`, `dash_data.py`, `dash_plots.py` | Streamlit dashboard (data layer + figures + app) |
| `run_all.py` | reproduces everything |

## Task 4 configurations

- C0: nearest capable vehicle, A* routes, no schedule.
- C1: CSP schedule + planner.
- C2: C1 + risk-aware route costs from the Bayesian network.

Reported as mean +- 95% CI (t-distribution) over the simulated days, plus paired differences.

## Reproducibility notes

- Seeds derive from the CMS IDs, so reruns give the same numbers on one machine. Stochastic trajectories are chaotic, so
  tiny floating-point differences between machines can change individual days; use the numbers produced on the machine used for the report.
- The CSP uses a node limit (not wall-clock) so results do not depend on machine speed.
- Only pgmpy is used as a library for inference; solvers, search, sampling and the simulation are our own code.

## Known limitations (also in the report)

- CSP improves on-time rate but raises cost and interceptions (it does not minimise distance).
- Risk-aware costs gave no measurable benefit in our simulation.
- Depot-bay rule is enforced in the schedule, not while driving.
- After a breakdown the CSP often times out and a greedy fallback is used (logged).
- Execution slot length (SLOT_EXEC) was chosen after seeing results; disclosed in the report.
- LLM dispatcher: tested on 10 requests only; wide CIs; Gemini API errors were retried, not counted as failures.
