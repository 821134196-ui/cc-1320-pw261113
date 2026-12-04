#!/usr/bin/env python3
"""Correctness & resilience verification entry point.

Runs:
  1. dense-vs-sparse gradient/weight equivalence sweep over sparsity mutations;
  2. the full scenario: dynamic routing across abrupt density jumps +
     scripted read failures with retries + deterministic mid-batch cancel,
     then resume over the same ledger/model;
  3. exact-once ledger audit (every sample committed exactly once);
  4. deterministic sequential parity: dynamic routing vs all-expand final
     weights/losses agree.

Exit code 0 iff every check passes.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# The executor's own worker slots provide concurrency; never let nested
# BLAS/OMP thread pools oversubscribe the (cgroup-limited) CPUs and distort
# slot-occupancy timings. Must be set before numpy is imported.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

try:
    import numpy  # noqa: F401
except ImportError:
    venv_py = os.path.join(ROOT, ".venv", "bin", "python")
    if os.path.exists(venv_py):
        os.execv(venv_py, [venv_py, os.path.abspath(__file__), *sys.argv[1:]])
    print("numpy is required. Create the venv with: python3 -m venv .venv && "
          ".venv/bin/pip install -r requirements.txt", file=sys.stderr)
    raise

from sparse_exec.scenarios import (  # noqa: E402
    run_resilience_scenario, VERIFY_SCALE, QUICK_SCALE, ARTIFACT_DIR,
)


def main() -> int:
    quick = "--quick" in sys.argv
    scale = QUICK_SCALE if quick else VERIFY_SCALE
    print("=" * 78)
    print(f"Sparse training executor — verification  (scale={scale.name}, "
          f"batches={scale.n_batches}, B={scale.B}, D={scale.D}, slots={scale.slots})")
    print("=" * 78)
    report = run_resilience_scenario(scale, cancel_target=min(10, scale.n_batches - 2),
                                     artifact_dir=ARTIFACT_DIR, verbose=True)
    print("-" * 78)
    audit = report["audit"]
    print(json.dumps({
        "audit": {k: v for k, v in audit.items() if not k.startswith(("missing", "duplicated"))},
        "routes_seen": report["routes_seen"],
        "route_switches": report["route_switches"],
        "cross_check": report["cross_check"],
        "sequential_parity": report["sequential_parity"],
        "equivalence_sweep": report["equivalence_sweep"],
        "artifact": os.path.join(ARTIFACT_DIR, "verification_report.json"),
    }, indent=2, default=str))
    ok = audit["ok"] and report["cross_check"]["max_grad_rel_err"] <= 1e-7 \
        and report["sequential_parity"]["W_max_rel_diff"] < 1e-8 \
        and report["equivalence_sweep"]["worst_grad_rel"] < 1e-9
    print("=" * 78)
    print("VERIFICATION PASSED" if ok else "VERIFICATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
