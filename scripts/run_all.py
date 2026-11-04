"""Run the whole simulation backend end to end and collect the results.

  python scripts/run_all.py                         # everything except recording (sessions already exist)
  python scripts/run_all.py --record                # also (re)record sessions in Habitat first
  python scripts/run_all.py --quick                 # fast demo: 5 localisation queries per session, no brute force
  python scripts/run_all.py --only changes report   # run selected stages

Stages (in order):
  record    record sessions in Habitat              scripts/record_session.py   (Habitat conda env)
  check     sanity-check every session              scripts/check_session.py
  maps      TSDF map (mesh + top-down) per session  scripts/build_tsdf.py
  changes   change detection vs the reference       scripts/detect_changes.py
  localise  cold-start relocalisation               scripts/localise.py         (needs PyTorch)
  report    collect tables and figures              results/REPORT.md

Two Python environments are used: the Habitat conda env (`lifelong`, Python 3.9) for recording, and the
project venv (`.venv`, with PyTorch) for everything else. Both are found automatically; override with
--sim-python / --py. Each stage's output is also saved to results/logs/<stage>.log.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
STAGES = ["record", "check", "maps", "changes", "localise", "report"]


def has_module(python, module):
    if not python or not os.path.exists(python):
        return False
    return subprocess.run([python, "-c", f"import {module}"], capture_output=True).returncode == 0


def find_python(explicit, module, candidates):
    for p in [explicit, *candidates]:
        if p and has_module(p, module):
            return p
    return None


def run(stage, cmd, log_dir):
    """Run a command from the repo root, streaming output to the console and to results/logs/<stage>.log."""
    os.makedirs(log_dir, exist_ok=True)
    print(f"\n{'=' * 78}\n[{stage}] {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with open(os.path.join(log_dir, f"{stage}.log"), "a") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        out = []
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
            out.append(line)
        p.wait()
    return p.returncode, "".join(out), time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--ref", default="S1")
    ap.add_argument("--queries", nargs="+", default=["S1b", "S2", "S3"])
    ap.add_argument("--record", action="store_true", help="record sessions (otherwise only missing ones are recorded)")
    ap.add_argument("--only", nargs="+", choices=STAGES, help="run only these stages")
    ap.add_argument("--skip", nargs="+", choices=STAGES, default=[], help="skip these stages")
    ap.add_argument("--quick", action="store_true", help="5 localisation queries per session, no brute force")
    ap.add_argument("--sim-python", help="Python of the Habitat env (default: conda env 'lifelong')")
    ap.add_argument("--py", help="Python with PyTorch/Open3D (default: this Python, else .venv)")
    a = ap.parse_args()

    os.chdir(ROOT)
    sessions = [a.ref] + a.queries
    log_dir = os.path.join("results", "logs")
    stages = a.only or [s for s in STAGES if s not in a.skip]

    py = find_python(a.py, "open3d", [sys.executable, os.path.join(ROOT, ".venv", "bin", "python")])
    torch_py = find_python(a.py, "torch", [sys.executable, os.path.join(ROOT, ".venv", "bin", "python")])
    home = os.path.expanduser("~")
    sim_py = find_python(a.sim_python, "habitat_sim", [os.environ.get("LIFELONG_SIM_PYTHON")] + [
        os.path.join(home, d, "envs", "lifelong", "bin", "python") for d in ("miniforge3", "miniconda3", "anaconda3")])

    missing = [s for s in sessions if not os.path.exists(os.path.join(a.root, s, "poses.npy"))]
    if "record" in stages and not a.record and not missing:
        stages.remove("record")  # sessions exist and recording was not asked for
    print(f"repo: {ROOT}\nstages: {', '.join(stages)}\nsessions: {', '.join(sessions)}"
          + (f" (missing: {', '.join(missing)})" if missing else ""))
    print(f"python (maps, changes): {py}\npython (localise): {torch_py}\npython (Habitat): {sim_py}")

    status = {}

    def record(stage, rc, secs, note=""):
        status[stage] = ("ok" if rc == 0 else "FAILED", secs, note)

    # ------------------------------------------------------------------ record
    if "record" in stages:
        todo = sessions if a.record else missing
        if not sim_py:
            print("[record] Habitat Python not found; activate the 'lifelong' conda env or pass --sim-python")
            record("record", 1, 0, "Habitat env not found")
        else:
            rc, _, secs = run("record", [sim_py, "scripts/record_session.py", "--session", *todo, "--overwrite"],
                              log_dir)
            record("record", rc, secs, f"{len(todo)} sessions")

    # ------------------------------------------------------------------ check
    if "check" in stages:
        t0, fails = time.time(), []
        for s in sessions:
            cmd = [py or sys.executable, "scripts/check_session.py", os.path.join(a.root, s)]
            if s != a.ref:
                cmd += ["--ref", os.path.join(a.root, a.ref)]
            rc, out, _ = run("check", cmd, log_dir)
            if rc != 0 or "ALL CHECKS PASSED" not in out:
                fails.append(s)
        record("check", len(fails), time.time() - t0,
               "all sessions passed" if not fails else f"failed: {', '.join(fails)}")

    # ------------------------------------------------------------------ maps
    if "maps" in stages:
        if not py:
            record("maps", 1, 0, "Open3D Python not found")
        else:
            # One process per session: build_tsdf.py pre-allocates ~4 GB per grid, and running several sessions
            # in one process keeps the previous grid alive while the next one is built.
            t0, fails = time.time(), []
            os.makedirs(os.path.join("results", "figures"), exist_ok=True)
            for s in sessions:
                rc, _, _ = run("maps", [py, "scripts/build_tsdf.py", os.path.join(a.root, s),
                                        "--max-depth", "6.0", "--every", "2"], log_dir)
                src = os.path.join(a.root, s, "tsdf_topdown.png")
                if rc == 0 and os.path.exists(src):
                    shutil.copy(src, os.path.join("results", "figures", f"map_{s}.png"))
                else:
                    fails.append(s)
            record("maps", len(fails), time.time() - t0,
                   "mesh + top-down per session" if not fails else f"failed: {', '.join(fails)}")

    # ------------------------------------------------------------------ changes
    if "changes" in stages:
        rc, _, secs = run("changes", [py or sys.executable, "scripts/detect_changes.py", "--root", a.root,
                                      "--ref", a.ref, "--query", *a.queries], log_dir)
        record("changes", rc, secs)

    # ------------------------------------------------------------------ localise
    if "localise" in stages:
        if not torch_py:
            print("[localise] PyTorch not found; run from the .venv or pass --py")
            record("localise", 1, 0, "PyTorch env not found")
        else:
            cmd = [torch_py, "scripts/localise.py", "--root", a.root, "--db", a.ref, "--query", *a.queries,
                   "--min-consistency", "0.8"]
            cmd += ["--spread", "5", "--no-plain"] if a.quick else ["--brute-force"]
            rc, _, secs = run("localise", cmd, log_dir)
            os.makedirs(os.path.join("results", "figures"), exist_ok=True)
            for f in glob.glob(os.path.join("results", "localisation", "failures", "*.png")):
                shutil.copy(f, os.path.join("results", "figures", "loc_failure_" + os.path.basename(f)))
            record("localise", rc, secs, "quick" if a.quick else "full")

    # ------------------------------------------------------------------ report
    if "report" in stages:
        t0 = time.time()
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        lines = ["# Lifelong mapping: simulation results", "",
                 f"Generated {datetime.now():%Y-%m-%d %H:%M} by `scripts/run_all.py`, commit `{commit or '?'}`. "
                 f"Reference session {a.ref}; queries {', '.join(a.queries)} (Habitat, ReplicaCAD apt_0).", "",
                 "## Pipeline run", "", "| Stage | Status | Time (s) | Note |", "|---|---|---|---|"]
        for s in STAGES:
            if s in status:
                st, secs, note = status[s]
                lines.append(f"| {s} | {st} | {secs:.0f} | {note} |")
        for title, path in (("Change detection", "results/change/metrics.md"),
                            ("Relocalisation", "results/localisation/summary.md")):
            lines += ["", f"## {title}", ""]
            if os.path.exists(path):
                body = open(path).read().splitlines()
                lines += [ln for ln in body if not ln.startswith("# ")]
            else:
                lines.append(f"(not available: {path} missing)")
        figs = sorted(glob.glob(os.path.join("results", "figures", "*.png")))
        lines += ["", "## Figures", ""] + [f"- `{f}`" for f in figs]
        with open(os.path.join("results", "REPORT.md"), "w") as f:
            f.write("\n".join(lines) + "\n")
        record("report", 0, time.time() - t0, "results/REPORT.md")

    print(f"\n{'=' * 78}\nSUMMARY")
    for s in STAGES:
        if s in status:
            st, secs, note = status[s]
            print(f"  {s:<9} {st:<7} {secs:6.0f}s  {note}")
    if "report" in status:
        print("\nfull report: results/REPORT.md   logs: results/logs/")
    sys.exit(0 if all(v[0] == "ok" for v in status.values()) else 1)


if __name__ == "__main__":
    main()
