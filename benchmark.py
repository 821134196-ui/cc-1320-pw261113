#!/usr/bin/env python3
"""Fixed-path vs dynamic-routing benchmark.

Examples
--------
    python3 benchmark.py --all              # full-scale comparison (subprocess per policy)
    python3 benchmark.py --all --quick     # small smoke scale
    python3 benchmark.py --one --policy dynamic   # single policy (used by --all)

Outputs under artifacts/:
    raw/<policy>.json                 machine-readable metrics (+ full report in _<i>.json)
    occupancy_<policy>.csv            sampled slot occupancy / queue depth
    timeline_<policy>_timeline.csv    per-batch route, stage timings, status
    benchmark_report.md                comparison tables and analysis
    occupancy_comparison.png          occupancy curves + makespan/utilization chart
"""

import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Pin nested linear-algebra thread pools to 1: concurrency comes from the
# executor's shared slots, so BLAS threads must not oversubscribe them (the
# container has a 2-CPU cgroup quota while 12 CPUs are visible).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

try:
    import numpy  # noqa: F401
except ImportError:
    venv_py = os.path.join(ROOT, ".venv", "bin", "python")
    if os.path.exists(venv_py):
        os.execv(venv_py, [venv_py, os.path.abspath(__file__), *sys.argv[1:]])
    print("numpy is required: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt",
          file=sys.stderr)
    raise

from sparse_exec.scenarios import (  # noqa: E402
    run_policy_benchmark, FULL_SCALE, QUICK_SCALE, ARTIFACT_DIR,
)
from sparse_exec.metrics import render_comparison_md, plot_comparison, write_json  # noqa: E402

POLICIES = ["fixed_expand", "dynamic", "fixed_sparse"]


def run_one(policy: str, quick: bool, repeats: int) -> int:
    scale = QUICK_SCALE if quick else FULL_SCALE
    run_policy_benchmark(policy, scale, artifact_dir=ARTIFACT_DIR, repeats=repeats)
    return 0


def build_scale_info(scale, summaries: dict) -> dict:
    scale_info = {
        "policy_runs": ", ".join(POLICIES),
        "n_batches": scale.n_batches,
        "batch_B_samples": scale.B,
        "feature_dim_D": scale.D,
        "shared_slots": scale.slots,
        "reader_threads": scale.read_workers,
        "chunk_size": scale.chunk_size,
        "io_delay_s_uniform": list(scale.io_delay),
        "seed": scale.seed,
        "cpu_quota": "cgroup cpu.max=200000/100000 (2 CPUs); BLAS/OMP threads pinned to 1",
        "memory_limit": "cgroup memory.max=4294967296 (4 GiB)",
        "schedule": "6 phases with abrupt density jumps "
                    "(dense~0.55-0.72 / sparse~0.005-0.010)",
    }
    dyn_router = summaries.get("dynamic", {}).get("router", {})
    if dyn_router.get("calib_meta"):
        scale_info["dynamic_calibration"] = dyn_router["calib_meta"]
        scale_info["dynamic_d_star"] = dyn_router.get("d_star")
    return scale_info


def render_artifacts(summaries: dict, scale, *, artifact_dir: str = ARTIFACT_DIR) -> None:
    """Write benchmark_report.md, occupancy_comparison.png, comparison.json."""
    series_paths = {p: summaries[p]["series_csv"] for p in POLICIES if p in summaries}
    timeline_paths = {p: summaries[p].get("timeline_csv") for p in POLICIES if p in summaries}
    scale_info = build_scale_info(scale, summaries)
    md = render_comparison_md(summaries, scale_info)
    md_path = os.path.join(artifact_dir, "benchmark_report.md")
    with open(md_path, "w") as f:
        f.write(md)
    print(f"\nwrote {md_path}")

    png_path = os.path.join(artifact_dir, "occupancy_comparison.png")
    result = plot_comparison(summaries, series_paths, png_path, timeline_paths=timeline_paths)
    print(f"chart: {result}")

    write_json({"scale": scale_info, "summaries": summaries},
               os.path.join(artifact_dir, "comparison.json"))

    print_headline(summaries)


def print_headline(summaries: dict) -> None:
    print("\n" + "=" * 78)
    print(f"{'policy':<14}{'makespan(s)':>13}{'utilization':>13}{'meanBusy':>10}"
          f"{'busySlot-s':>12}{'waitP95(ms)':>13}")
    for p in POLICIES:
        if p not in summaries:
            continue
        s = summaries[p]
        print(f"{p:<14}{s['makespan_s']:>13.3f}{s['slot_utilization']:>13.3f}"
              f"{s['sampled_mean_busy_slots']:>10.2f}{s['slot_busy_seconds']:>12.3f}"
              f"{s['p95_queue_wait_ms']:>13.2f}")
    if "fixed_expand" in summaries and "dynamic" in summaries:
        fe, dy = summaries["fixed_expand"], summaries["dynamic"]
        delta = 100.0 * (dy["makespan_s"] - fe["makespan_s"]) / fe["makespan_s"]
        print("-" * 78)
        print(f"dynamic vs fixed_expand: makespan {dy['makespan_s']:.3f}s vs "
              f"{fe['makespan_s']:.3f}s ({delta:+.1f}%); "
              f"slot-busy {dy['slot_busy_seconds']:.2f}s vs {fe['slot_busy_seconds']:.2f}s")


def report_only(quick: bool) -> int:
    """Re-render report/chart/comparison.json from artifacts/raw/<policy>.json."""
    scale = QUICK_SCALE if quick else FULL_SCALE
    summaries = {}
    for policy in POLICIES:
        path = os.path.join(ARTIFACT_DIR, "raw", f"{policy}.json")
        if not os.path.exists(path):
            print(f"missing {path}; run benchmark first", file=sys.stderr)
            return 2
        with open(path) as f:
            summaries[policy] = json.load(f)["summary"]
    render_artifacts(summaries, scale)
    return 0


def run_all(quick: bool, repeats: int) -> int:
    scale = QUICK_SCALE if quick else FULL_SCALE
    os.makedirs(os.path.join(ARTIFACT_DIR, "raw"), exist_ok=True)
    for policy in POLICIES:
        cmd = [sys.executable, os.path.abspath(__file__), "--one", "--policy", policy,
               "--repeats", str(repeats)]
        if quick:
            cmd.append("--quick")
        print(f"\n=== running policy {policy} in subprocess ===", flush=True)
        child_env = dict(os.environ)
        for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            child_env.setdefault(_var, "1")
        proc = subprocess.run(cmd, cwd=ROOT, env=child_env)
        if proc.returncode != 0:
            print(f"policy {policy} failed with exit {proc.returncode}", file=sys.stderr)
            return proc.returncode
    summaries = {}
    for policy in POLICIES:
        with open(os.path.join(ARTIFACT_DIR, "raw", f"{policy}.json")) as f:
            data = json.load(f)
        summaries[policy] = data["summary"]
    render_artifacts(summaries, scale)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help="run all policies and compare")
    ap.add_argument("--one", action="store_true", help="run a single policy")
    ap.add_argument("--policy", choices=POLICIES, default="dynamic")
    ap.add_argument("--quick", action="store_true", help="small smoke scale")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--report-only", action="store_true",
                    help="re-render report/chart from artifacts/raw/*.json without running")
    args = ap.parse_args()
    if args.report_only:
        return report_only(args.quick)
    if args.one:
        return run_one(args.policy, args.quick, args.repeats)
    return run_all(args.quick, args.repeats)


if __name__ == "__main__":
    raise SystemExit(main())
