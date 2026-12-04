#!/usr/bin/env python3
"""Crossover probe at the FULL benchmark dimensions (supporting evidence).

The benchmark calibrates :class:`DynamicRouter` on a compact density grid
(B=128, D=4096) and routes full-scale batches (B=256, D=16384) by the fitted
density crossover d*.  Density is a scale-free cost ratio, but this script
verifies the transfer empirically: it times BOTH real kernels on actual
full-scale schedule batches spanning every phase and checks that the router's
choice equals the measured-cheaper path on every probe batch.

Outputs: ``artifacts/crossover_check.json`` and a printed table.

Run with the project venv (thread pins are applied here before numpy import):
    .venv/bin/python probe_crossover.py
"""

import json
import os
import sys
import time
import resource

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

try:
    import numpy as np  # noqa: F401
except ImportError:
    venv_py = os.path.join(ROOT, ".venv", "bin", "python")
    if os.path.exists(venv_py):
        os.execv(venv_py, [venv_py, os.path.abspath(__file__), *sys.argv[1:]])
    raise

from sparse_exec.scenarios import FULL_SCALE, ARTIFACT_DIR, make_source, make_router  # noqa: E402
from sparse_exec.kernels import run_expand, run_sparse  # noqa: E402


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> int:
    scale = FULL_SCALE
    source = make_source(scale)
    t0 = time.perf_counter()
    preloaded_nnz = source.preload()
    preload_s = time.perf_counter() - t0

    router = make_router("dynamic", scale, calibrate=True)
    calib = router.info()

    rng = np.random.default_rng(0)
    W = rng.normal(0.0, 0.1, size=(scale.D, scale.K))
    b = np.zeros(scale.K)

    # One representative batch per schedule phase (phase boundaries from the
    # default 6-phase schedule: 0-13, 14-27, 28-43, 44-59, 60-73, 74-95).
    picks = [0, 20, 30, 50, 65, 80]
    checks = []
    all_match = True
    for bid in picks:
        batch = source.make_batch(bid)
        te, ts = [], []
        for _ in range(3):
            re_ = run_expand(batch, W, b, l2=1e-4, chunk_size=scale.chunk_size)
            rs = run_sparse(batch, W, b, l2=1e-4, chunk_size=scale.chunk_size)
            te.append(re_.expand_s + re_.compute_s)
            ts.append(rs.compute_s)
        expand_ms = float(np.median(te) * 1000)
        sparse_ms = float(np.median(ts) * 1000)
        chosen = router.route(batch).route
        cheaper = "sparse" if sparse_ms < expand_ms else "expand"
        match = chosen == cheaper
        all_match &= match
        checks.append({
            "bid": bid, "phase": batch.phase, "density": batch.density,
            "nnz": batch.nnz,
            "expand_median_ms": round(expand_ms, 3),
            "sparse_median_ms": round(sparse_ms, 3),
            "router_chose": chosen, "measured_cheaper": cheaper, "match": match,
            "speedup_of_chosen": round(
                (max(expand_ms, sparse_ms) / min(expand_ms, sparse_ms)), 2),
        })
        print(f"bid={bid:>3} {batch.phase:<16} d={batch.density:.5f} "
              f"expand={expand_ms:8.2f}ms sparse={sparse_ms:8.2f}ms "
              f"route={chosen:<7} cheaper={cheaper:<7} {'OK' if match else 'MISMATCH'}")

    result = {
        "scale": {"n_batches": scale.n_batches, "B": scale.B, "D": scale.D,
                  "K": scale.K, "chunk_size": scale.chunk_size},
        "preload_s": round(preload_s, 2),
        "preloaded_nnz": preloaded_nnz,
        "peak_rss_mb": round(rss_mb(), 1),
        "calibrated_d_star": router.d_star,
        "calib_meta": calib["calib_meta"],
        "calibration_table": calib["calibration"],
        "full_dimension_checks": checks,
        "all_routes_match_measured_cheaper": bool(all_match),
    }
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    out = os.path.join(ARTIFACT_DIR, "crossover_check.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nd_star={router.d_star:.5f}; all match={all_match}; wrote {out}; "
          f"rss={result['peak_rss_mb']:.0f}MB")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
