"""
run_all.py - ONE command reproduces every result of the project.

    python run_all.py              full run (all tasks; dispatcher uses Gemini if GEMINI_API_KEY is set,
                                   otherwise the offline mock backend, and says so)
    python run_all.py --mock       force the offline mock LLM
    python run_all.py --skip=csp,task1     skip some steps (names below)

Steps (in order; each one writes into results/):
    task3  risk.py          Bayesian network (pgmpy + own rejection sampling) -> task3_cpts.json (needed later)
    task2  csp.py           CSP fleet scheduling (backtracking + min-conflicts)
    task1  task1_rival.py   Minimax / Alpha-Beta rival, 100 games, CIs
    task4  system.py        daily simulation, C0 / C1 / C2 over N days with mean +- 95% CI
    llm    dispatcher.py    LLM dispatcher, 10 requests, with / without validation layer
"""
import os
import subprocess
import sys
import time

from config import STAMP

STEPS = [
    ("task3", "risk.py", []),
    ("task2", "csp.py", []),
    ("task1", "task1_rival.py", []),
    ("task4", "system.py", []),
    ("llm", "dispatcher.py", []),
]


def main():
    args = sys.argv[1:]
    skip = set()
    for a in args:
        if a.startswith("--skip="):
            skip = set(a.split("=", 1)[1].split(","))
    mock = "--mock" in args or not os.environ.get("GEMINI_API_KEY")
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "results"), exist_ok=True)

    print(STAMP)
    if mock and "llm" not in skip and not os.path.exists(os.path.join(here, "results", "task4_dispatcher.json")):
        print("note: no GEMINI_API_KEY (or --mock) -> dispatcher runs with the OFFLINE MOCK backend, "
              "not a real LLM. Set GEMINI_API_KEY for the real run.")
    t_all = time.time()
    summary = []
    for name, script, extra in STEPS:
        if name in skip:
            print(f"\n--- skipping {name} ({script})")
            continue
        if name == "llm" and mock and os.path.exists(os.path.join(here, "results", "task4_dispatcher.json")) \
                and "--mock" not in args:
            # keep the saved real-Gemini results: just print them instead of overwriting with mock output
            extra = ["--summary"]
            print("(saved Gemini results found -> printing them, not overwriting with the mock backend)")
            cmd = [sys.executable, script] + extra
        else:
            cmd = [sys.executable, script] + extra + (["--mock"] if name == "llm" and mock else [])
        print(f"\n=== [{name}] {' '.join(cmd)}", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=here)
        dt = time.time() - t0
        summary.append((name, script, rc, dt))
        if rc != 0:
            print(f"\nSTEP {name} FAILED (exit code {rc}); stopping.")
            break

    print("\n=== SUMMARY")
    for name, script, rc, dt in summary:
        print(f"  {name:6s} {script:16s} {'OK' if rc == 0 else 'FAILED':7s} {dt:7.1f}s")
    print(f"  total {time.time() - t_all:.1f}s  | outputs are in the results/ folder")
    print(STAMP)
    sys.exit(0 if all(r[2] == 0 for r in summary) else 1)


if __name__ == "__main__":
    main()
