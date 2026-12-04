"""Sparse batch data model and deterministic workload generation.

A :class:`SparseBatch` is stored in CSR-like form (entries grouped by sample):

* ``indptr``   ``(B+1,)`` offsets into the entry arrays;
* ``cols``     ``(nnz,)`` feature column of every nonzero entry;
* ``vals``     ``(nnz,)`` feature value;
* ``y``        ``(B,)``   binary labels;
* ``w``        ``(B,)``   per-sample weights (identical for both paths).

Coordinates are unique per ``(sample, feature)``; the dense expansion path
therefore uses a plain scatter assignment and the sparse path uses the same
entries directly -- the two are mathematically the same matrix.

The workload is a sequence of *phases* with abrupt density jumps (the
"sparsity mutation" used by the verification and the router benchmark).
Batches are generated lazily and deterministically from ``(seed, batch_id)``
so that interruption + resume reproduces exactly the same records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class ReadError(RuntimeError):
    """Raised by the simulated reader when a batch read fails."""


@dataclass
class Phase:
    name: str
    n_batches: int
    density_mean: float
    density_jitter: float

    @property
    def density_lo(self) -> float:
        return max(1e-5, self.density_mean - self.density_jitter)

    @property
    def density_hi(self) -> float:
        return min(1.0, self.density_mean + self.density_jitter)


def build_schedule(
    n_batches: int = 96,
    *,
    phase_lengths: Optional[Sequence[int]] = None,
    densities: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[Phase]:
    """Build a phase schedule whose total length equals ``n_batches``.

    Default schedule alternates dense and ultra-sparse regimes with abrupt
    jumps (mutation).  When ``phase_lengths``/``densities`` are given they
    are cycled/trimmed to ``n_batches``.
    """
    if phase_lengths is None:
        # 6 phases: dense -> sparse(mutation down) -> dense(up) -> sparse -> dense -> sparse
        base = [14, 14, 16, 16, 14, 22]
        phase_lengths = base
    if densities is None:
        densities = [
            (0.62, 0.05),   # dense-a
            (0.006, 0.002),  # ultra-sparse-a (sharp drop)
            (0.72, 0.04),   # dense-b (sharp rise)
            (0.010, 0.003),  # sparse-b
            (0.55, 0.06),   # dense-c
            (0.005, 0.002),  # ultra-sparse-c
        ]

    phases: List[Phase] = []
    total = 0
    for idx, length in enumerate(phase_lengths):
        length = int(length)
        if total + length > n_batches:
            length = n_batches - total
        if length <= 0:
            break
        mean, jitter = densities[idx % len(densities)]
        phases.append(Phase(f"phase{len(phases)}-{_density_kind(mean)}", length, mean, jitter))
        total += length
        if total >= n_batches:
            break
    if total < n_batches:
        # Pad with a final sparse-ish phase.
        phases.append(Phase("tail-sparse", n_batches - total, 0.01, 0.003))
    return phases


def _density_kind(mean: float) -> str:
    return "dense" if mean >= 0.1 else "sparse"


@dataclass
class SparseBatch:
    batch_id: int
    sample_ids: np.ndarray          # int64 [B], globally unique
    indptr: np.ndarray             # int64 [B+1]
    cols: np.ndarray               # int64 [nnz]
    vals: np.ndarray               # float64 [nnz]
    y: np.ndarray                  # int64 [B] class labels in [0, K)
    w: np.ndarray                  # float64 [B]
    D: int
    density: float
    phase: str
    density_target: float = 0.0
    K: int = 8

    @property
    def B(self) -> int:
        return self.sample_ids.shape[0]

    @property
    def nnz(self) -> int:
        return int(self.cols.shape[0])

    def rows(self) -> np.ndarray:
        """Return the per-entry local sample index (inverse of indptr)."""
        counts = np.diff(self.indptr)
        return np.repeat(np.arange(self.B, dtype=np.int64), counts)

    def to_dense(self) -> np.ndarray:
        """Pre-expand the sparse batch into a dense ``(B, D)`` matrix."""
        X = np.zeros((self.B, self.D), dtype=np.float64)
        X[self.rows(), self.cols] = self.vals
        return X

    def entry_bytes(self) -> int:
        return int(
            self.indptr.nbytes + self.cols.nbytes + self.vals.nbytes
            + self.y.nbytes + self.w.nbytes + self.sample_ids.nbytes
        )


class BatchSource:
    """Deterministic lazy source of :class:`SparseBatch` records.

    Generation for batch ``bid`` only depends on ``(seed, bid)`` plus the
    phase schedule, so a resumed run reconstructs byte-identical inputs.
    """

    def __init__(
        self,
        n_batches: int = 96,
        B: int = 256,
        D: int = 16384,
        K: int = 8,
        seed: int = 1320,
        schedule: Optional[List[Phase]] = None,
        weight_range: Tuple[float, float] = (0.25, 2.0),
        feature_scale: float = 1.0,
        label_signal: float = 1.0,
        info_cols: int = 16,
    ) -> None:
        self.n_batches = int(n_batches)
        self.B = int(B)
        self.D = int(D)
        self.K = int(K)
        self.seed = int(seed)
        self.schedule = schedule or build_schedule(n_batches)
        self.weight_range = weight_range
        self.feature_scale = feature_scale
        self.label_signal = label_signal
        # The first ``info_cols`` features are always present in every sample:
        # they carry the teacher signal so the demo training actually learns,
        # even in the ultra-sparse phases where random background columns are
        # almost never sampled.
        self.info_cols = min(int(info_cols), self.D)
        self._cache: Dict[int, SparseBatch] = {}
        self._phase_of: List[Phase] = []
        self._phase_index_of: List[int] = []
        for pi, ph in enumerate(self.schedule):
            for _ in range(ph.n_batches):
                self._phase_of.append(ph)
                self._phase_index_of.append(pi)
        assert len(self._phase_of) >= self.n_batches

        # Fixed multiclass teacher coefficients.
        trng = np.random.default_rng(self.seed ^ 0x5EED)
        self.W_true = trng.normal(0.0, 0.4, size=(self.D, self.K))
        self.W_true[self.info_cols:, :] *= 0.12  # signal concentrated in info cols
        self.b_true = trng.normal(0.0, 0.3, size=self.K)

    def preload(self) -> int:
        """Materialise every batch once (dataset setup, outside timed runs)."""
        for bid in range(self.n_batches):
            if bid not in self._cache:
                self._cache[bid] = self._generate(bid)
        return sum(b.nnz for b in self._cache.values())

    def phase_for(self, bid: int) -> Phase:
        return self._phase_of[bid]

    def phase_index_for(self, bid: int) -> int:
        return self._phase_index_of[bid]

    def density_schedule(self) -> np.ndarray:
        """Nominal target density per batch (schedule means)."""
        return np.array([self._phase_of[b].density_mean for b in range(self.n_batches)],
                        dtype=np.float64)

    def make_batch(self, bid: int) -> SparseBatch:
        if bid in self._cache:
            return self._cache[bid]
        return self._generate(bid)

    def _generate(self, bid: int) -> SparseBatch:
        if not (0 <= bid < self.n_batches):
            raise IndexError(f"batch id {bid} out of range [0, {self.n_batches})")
        ph = self._phase_of[bid]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, bid]).generate_state(4))

        density = float(np.clip(
            ph.density_mean + rng.uniform(-ph.density_jitter, ph.density_jitter),
            1e-5, 1.0,
        ))
        B, D, K = self.B, self.D, self.K
        info = self.info_cols
        target_nnz = int(round(density * B * D))
        # Distribute non-zeros across samples while keeping every sample
        # non-empty and coordinates unique per (sample, feature).
        base = target_nnz // B
        rem = target_nnz - base * B
        counts = np.full(B, max(info + 1, base), dtype=np.int64)
        if rem > 0:
            extra = rng.choice(B, size=rem, replace=True)
            for i in extra:
                counts[i] += 1

        cols_parts: List[np.ndarray] = []
        vals_parts: List[np.ndarray] = []
        indptr = np.zeros(B + 1, dtype=np.int64)
        labels = np.zeros(B, dtype=np.int64)
        info_cols_arr = np.arange(info, dtype=np.int64)
        for i in range(B):
            k = int(counts[i])
            # Always include the informative columns for this sample.
            v_info = rng.normal(0.0, self.feature_scale, size=info).astype(np.float64)
            if k <= info:
                c = info_cols_arr.copy()
                v = v_info[:k]
                c = c[:k]
            else:
                k_bg = k - info
                if k_bg >= D - info:
                    bg = np.arange(info, D, dtype=np.int64)
                else:
                    bg = (rng.choice(D - info, size=k_bg, replace=False)
                          .astype(np.int64) + info)
                c = np.concatenate([info_cols_arr, bg])
                v_bg = rng.normal(0.0, self.feature_scale, size=k_bg).astype(np.float64)
                v = np.concatenate([v_info, v_bg])
            cols_parts.append(c)
            vals_parts.append(v)
            indptr[i + 1] = indptr[i] + c.shape[0]

            # Teacher multiclass label from the (always present) info features.
            z_t = v_info @ self.W_true[:info, :] + self.b_true
            z_t = z_t - z_t.max()
            p_t = np.exp(self.label_signal * z_t)
            p_t /= p_t.sum()
            labels[i] = int(rng.choice(K, p=p_t))

        cols = np.concatenate(cols_parts)
        vals = np.concatenate(vals_parts)
        y = labels

        w = rng.uniform(self.weight_range[0], self.weight_range[1], size=B).astype(np.float64)
        # Deterministically give a couple of samples zero weight in every
        # batch: weighted kernels must handle them identically on both paths.
        w[0] = 0.0
        w[B // 2] = 0.0

        sample_ids = (bid * B + np.arange(B, dtype=np.int64))
        return SparseBatch(
            batch_id=bid,
            sample_ids=sample_ids,
            indptr=indptr,
            cols=cols,
            vals=vals,
            y=y,
            w=w,
            D=D,
            density=float(cols.shape[0] / (B * D)),
            phase=ph.name,
            density_target=ph.density_mean,
            K=K,
        )


@dataclass
class FaultPlan:
    """Scripted read failures keyed by ``(batch_id, attempt_number)``.

    ``failures[bid]`` is the set of 1-based read attempts that raise
    :class:`ReadError`.  The reader retries, so every scripted fault is
    recoverable and no sample is ever dropped.
    """

    failures: Dict[int, set] = field(default_factory=dict)
    max_attempts: int = 6
    backoff_s: float = 0.002

    @classmethod
    def demo(cls, n_batches: int = 24) -> "FaultPlan":
        return cls(failures={
            3: {1},
            11: {1, 2},
            max(0, n_batches // 2 - 1): {1},
            n_batches - 2: {1, 2, 3},
        })

    def maybe_fail(self, bid: int, attempt: int) -> None:
        if attempt in self.failures.get(bid, ()):  # type: ignore[arg-type]
            raise ReadError(f"simulated read failure: batch={bid} attempt={attempt}")
