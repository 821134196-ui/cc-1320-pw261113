#!/usr/bin/env bash
# Unified entry point for the sparse-training executor deliverable.
#
#   ./run.sh verify [--quick]   # correctness + fault/resilience verification
#   ./run.sh test               # unittest suite
#   ./run.sh bench --all        # fixed_expand / dynamic / fixed_sparse comparison
#   ./run.sh bench --quick --all
#
# The container exposes 12 CPUs but has a cgroup quota of 2 CPUs and a 4 GiB
# memory cap.  The executor itself supplies the concurrency (N shared slots);
# nested BLAS/OMP pools must stay single-threaded or they oversubscribe the
# quota and distort occupancy timings.
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

PY=".venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "[run.sh] creating virtualenv at .venv ..."
  python3 -m venv .venv
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r requirements.txt
fi

case "${1:-verify}" in
  verify)
    shift
    exec "$PY" verify.py "$@"
    ;;
  test)
    shift
    exec "$PY" -m unittest discover -s tests -v "$@"
    ;;
  bench)
    shift
    exec "$PY" benchmark.py "$@"
    ;;
  probe)
    shift
    exec "$PY" probe_crossover.py "$@"
    ;;
  *)
    echo "usage: ./run.sh [verify|test|bench|probe] [args...]" >&2
    exit 2
    ;;
esac
