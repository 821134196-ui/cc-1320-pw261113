"""Weighted multiclass logistic model with a simple SGD update.

The model is intentionally small and transparent: the executor's guarantees
are about routing/accounting/equivalence, not about training scale.  Both
paths update the *same* parameter arrays with gradients that are mathematically
identical (see :mod:`sparse_exec.kernels`).
"""

from __future__ import annotations

import numpy as np


class WeightedLogistic:
    def __init__(self, D: int, K: int = 8, l2: float = 1e-4,
                 lr: float = 0.2, seed: int = 0) -> None:
        self.D = int(D)
        self.K = int(K)
        self.l2 = l2
        self.lr = lr
        self._init_seed = seed
        # Zero init makes ordered sequential reference runs reproducible
        # across path choices (summation order differs only at ~1e-15).
        self.W = np.zeros((self.D, self.K), dtype=np.float64)
        self.b = np.zeros(self.K, dtype=np.float64)
        self.step_count = 0

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        return self.W.copy(), self.b.copy()

    def apply(self, grad_W: np.ndarray, grad_b: np.ndarray) -> None:
        """Apply one SGD step with the batch gradient."""
        self.W -= self.lr * grad_W
        self.b -= self.lr * grad_b
        self.step_count += 1

    def clone_fresh(self) -> "WeightedLogistic":
        return WeightedLogistic(self.D, self.K, l2=self.l2, lr=self.lr,
                                seed=self._init_seed)
