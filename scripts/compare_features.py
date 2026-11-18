"""Compare local feature extractors and matchers inside our relocaliser (simulation, ground-truth poses).

  python scripts/compare_features.py                       # all 7 configurations, depth-checked variant only
  python scripts/compare_features.py --only superpoint+nn orb+nn
  python scripts/compare_features.py --with-plain           # also the variant without the depth check (2x slower)

Each configuration runs scripts/localise.py with the same queries (frame 0 + 20 spread frames of S1b, S2, S3),
the same SALAD retrieval, PnP and depth check; only the local features and the matcher change. Results per
configuration go to results/localisation/feat_<name>/, and the comparison to results/localisation/feature_comparison.md.

Design (two factors):
  features: SuperPoint, ALIKED, DISK (learned)  vs  SIFT, ORB (hand-crafted)
  matcher:  LightGlue (learned, per feature type)  vs  nearest neighbour + ratio test + mutual check (classic)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CONFIGS = [
    ("superpoint", "lightglue"),   # current pipeline
    ("superpoint", "nn"),
    ("aliked", "lightglue"),
    ("disk", "lightglue"),
    ("sift", "lightglue"),
    ("sift", "nn"),
    ("orb", "nn"),
]
KIND = {"superpoint": "learned", "aliked": "learned", "disk": "learned", "sift": "hand-crafted", "orb": "hand-crafted"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", nargs="+", default=["S1b", "S2", "S3"])
    ap.add_argument("--only", nargs="+", help="subset, e.g. superpoint+lightglue orb+nn")
    ap.add_argument("--with-plain", action="store_true", help="also run without the depth check")
    ap.add_argument("--min-consistency", type=float, default=0.8)
    ap.add_argument("--max-kpts", type=int, default=1024)
    ap.add_argument("--spread", type=int, default=20)
    a = ap.parse_args()
    os.chdir(ROOT)

    configs = [c for c in CONFIGS if not a.only or f"{c[0]}+{c[1]}" in a.only]
    results = []
    for feat, mat in configs:
        name = f"{feat}+{mat}"
        tag = f"feat_{feat}_{mat}"
        cmd = [sys.executable, "scripts/localise.py", "--query", *a.query, "--features", feat, "--matcher", mat,
               "--max-kpts", str(a.max_kpts), "--min-consistency", str(a.min_consistency),
               "--spread", str(a.spread), "--tag", tag]
        if not a.with_plain:
            cmd.append("--no-plain")
        print(f"\n{'=' * 78}\n[{name}] {' '.join(cmd)}\n{'=' * 78}", flush=True)
        t0 = time.time()
        rc = subprocess.run(cmd, env={**os.environ, "PYTHONUNBUFFERED": "1"}).returncode
        secs = time.time() - t0
        path = os.path.join("results", "localisation", tag, "summary.json")
        if rc != 0 or not os.path.exists(path):
            print(f"[{name}] FAILED (exit {rc})")
            results.append((feat, mat, None, secs))
            continue
        results.append((feat, mat, json.load(open(path)), secs))

    def row(summary, method, queries):
        for r in summary["rows"]:
            if r["session"] == "All" and r["method"] == method and r["queries"].startswith(queries):
                return r
        return None

    lines = ["# Local features and matchers for relocalisation (simulation)", "",
             f"Same 63 queries (frame 0 + {a.spread} spread frames of {', '.join(a.query)}), same SALAD top-5 "
             f"retrieval, EPnP-RANSAC + LM, depth check >= {a.min_consistency}; at most {a.max_kpts} keypoints. "
             "Only the local features and the matcher change.", "",
             "| Features | Type | Matcher | Success % | Wrong % | Refused % | Median t err (cm) | Median R err (deg) "
             "| Cold starts solved | Median time / query (s) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for feat, mat, summ, secs in results:
        if summ is None:
            lines.append(f"| {feat} | {KIND[feat]} | {mat} | failed | | | | | | |")
            continue
        r = row(summ, "depth-check", "all")
        c = row(summ, "depth-check", "cold")
        cold = f"{round(c['success'] * c['n'] / 100):d}/{int(c['n'])}" if c else "-"
        lines.append(f"| {feat} | {KIND[feat]} | {mat} | {r['success']:.0f} | {r['wrong']:.0f} | {r['refused']:.0f} | "
                     f"{r['med_t_cm']:.1f} | {r['med_r_deg']:.2f} | {cold} | {r['med_time']:.1f} |")
    if a.with_plain:
        lines += ["", "Without the depth check (plain: best candidate by PnP inliers):", "",
                  "| Features | Matcher | Success % | Wrong % | Refused % |", "|---|---|---|---|---|"]
        for feat, mat, summ, _ in results:
            r = row(summ, "plain", "all") if summ else None
            if r:
                lines.append(f"| {feat} | {mat} | {r['success']:.0f} | {r['wrong']:.0f} | {r['refused']:.0f} |")
    lines += ["", "Wrong = a pose returned outside 10 cm / 5 deg (the harmful case); refused = no pose returned. "
              "Medians count refusals as infinite. Time includes SALAD, extraction, matching against 5 candidates, "
              "PnP and the depth check, on CPU. Simulation: noise-free depth and exact keyframe poses (upper bound)."]
    out = os.path.join("results", "localisation", "feature_comparison.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines) + f"\n\nwrote {out}")


if __name__ == "__main__":
    main()
