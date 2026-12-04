"""Local sparse-training task executor.

Two equivalent compute paths share a bounded pool of worker slots:

* ``expand``  - pre-expand sparse COO/CSR batches into dense matrices and run
  dense linear-algebra kernels;
* ``sparse``  - feed the CSR entries directly to sparse accumulation kernels
  (``np.bincount``), materializing only O(nnz) storage.

The package also provides the reliability machinery used to prove that no
sample is lost across sparsity mutations, read failures and mid-batch
cancellation, plus the fixed-vs-dynamic routing benchmark.
"""

from .sparse_data import SparseBatch, BatchSource, build_schedule, ReadError
from .kernels import PathResult, run_path, assert_paths_equivalent
from .model import WeightedLogistic
from .router import FixedRouter, DynamicRouter, RouterDecision
from .ledger import SampleLedger
from .executor import BatchExecutor, CancelToken, CancelTrigger, RunReport
from .metrics import occupancy_metrics, policy_summary, write_series_csv

__all__ = [
    "SparseBatch",
    "BatchSource",
    "build_schedule",
    "ReadError",
    "PathResult",
    "run_path",
    "assert_paths_equivalent",
    "WeightedLogistic",
    "FixedRouter",
    "DynamicRouter",
    "RouterDecision",
    "SampleLedger",
    "BatchExecutor",
    "CancelToken",
    "CancelTrigger",
    "RunReport",
    "occupancy_metrics",
    "policy_summary",
    "write_series_csv",
]

__version__ = "1.0.0"
