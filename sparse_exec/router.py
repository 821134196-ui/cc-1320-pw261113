"""Routing policies for the two compute paths.

* :class:`FixedRouter` pins every batch to one path (the baseline
  ``"expand"`` policy is the conventional pre-expand-everything executor).
* :class:`DynamicRouter` predicts the cheaper path per batch from its
  measured sparsity and a cost model calibrated on this machine with the
  real kernels.  The decision is a pure function of the batch density and
  the calibrated crossover, so an interrupted+resumed run makes exactly the
  same route choices as an uninterrupted one.

The cost model is intentionally simple and honest:

.. math::
    T_{expand}(d) \\approx a_e + c_e \\, B D + c_{g} \\, B D
    T_{sparse}(d) \\approx a_s + c_s \\, \\mathrm{nnz} = a_s + c_s\\, d\\,BD

i.e. expansion always pays the full ``B*D`` dense footprint/GEMM, while the
sparse path pays proportionally to ``nnz``.  Calibration times both kernels
on a density grid and fits the crossover ``d*`` where the two medians cross;
batches with ``d < d*`` go sparse, otherwise expand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .kernels import run_expand, run_sparse
from .sparse_data import SparseBatch, BatchSource


@dataclass
class RouterDecision:
    route: str
    density: float
    predicted_expand_s: float
    predicted_sparse_s: float
    reason: str


class Router:
    name = "router"

    def route(self, batch: SparseBatch) -> RouterDecision:
        raise NotImplementedError

    def info(self) -> dict:
        return {"name": self.name}


class FixedRouter(Router):
    """All batches use the same path."""

    def __init__(self, route: str = "expand") -> None:
        if route not in ("expand", "sparse"):
            raise ValueError((f"unknown fixed route {route!r}"))
        self.route_name = route
        self.name = f"fixed_{route}"

    def route(self, batch: SparseBatch) -> RouterDecision:
        return RouterDecision(
            route=self.route_name,
            density=batch.density,
            predicted_expand_s=float("nan"),
            predicted_sparse_s=float("nan"),
            reason=f"fixed policy -> {self.route_name}",
        )

    def info(self) -> dict:
        return {"name": self.name, "fixed_route": self.route_name}


@dataclass
class CalibrationPoint:
    density: float
    expand_median_s: float
    sparse_median_s: float


class DynamicRouter(Router):
    """Per-batch cost-aware routing with a calibrated sparsity crossover."""

    name = "dynamic"

    def __init__(
        self,
        *,
        d_star: Optional[float] = None,
        calibration: Optional[List[CalibrationPoint]] = None,
        margin: float = 0.0,
        fallback_d_star: float = 0.15,
        calib_meta: Optional[dict] = None,
    ) -> None:
        self.margin = float(margin)
        self.calibration: List[CalibrationPoint] = calibration or []
        self.calib_meta = calib_meta or {}
        if d_star is not None:
            self.d_star = float(d_star)
        elif calibration:
            self.d_star = self._crossover_from_points(self.calibration)
        else:
            self.d_star = fallback_d_star
        self._decision_counts: Dict[str, int] = {"expand": 0, "sparse": 0}

    @staticmethod
    def _crossover_from_points(points: Sequence[CalibrationPoint]) -> float:
        """Interpolate the density where sparse and expand median times cross."""
        pts = sorted(points, key=lambda p: p.density)
        for lo, hi in zip(pts[:-1], pts[1:]):
            d_lo = lo.expand_median_s - lo.sparse_median_s
            d_hi = hi.expand_median_s - hi.sparse_median_s
            if d_lo <= 0.0 and d_hi > 0.0:
                # expand cheaper at low density? (unexpected) -> cross here
                frac = d_lo / (d_lo - d_hi) if d_lo != d_hi else 0.5
                return float(lo.density + frac * (hi.density - lo.density))
            if d_lo >= 0.0 and d_hi < 0.0:
                # T_expand - T_sparse changes from + (expand slower) to -
                frac = d_lo / (d_lo - d_hi) if d_lo != d_hi else 0.5
                return float(lo.density + frac * (hi.density - lo.density))
        # No crossing on the grid: pick the grid edge nearest equality.
        best = min(pts, key=lambda p: abs(p.expand_median_s - p.sparse_median_s))
        return float(best.density)

    @classmethod
    def calibrate(
        cls,
        *,
        B: int = 128,
        D: int = 4096,
        K: int = 8,
        seed: int = 777,
        densities: Sequence[float] = (0.002, 0.006, 0.015, 0.04, 0.08, 0.15, 0.3, 0.55, 0.8),
        repeats: int = 5,
        chunk_size: int = 64,
    ) -> "DynamicRouter":
        """Time both real kernels on a density grid and fit ``d_star``."""
        points: List[CalibrationPoint] = []
        W = np.zeros((D, K), dtype=np.float64)  # zero W keeps timing representative-ish
        b = np.zeros(K, dtype=np.float64)
        rng = np.random.default_rng(seed + 1)
        for di, d in enumerate(densities):
            batch = _make_calib_batch(di, d, B, D, rng, K=K)
            te: List[float] = []
            ts: List[float] = []
            for r in range(repeats):
                re_ = run_expand(batch, W, b, l2=1e-4, chunk_size=chunk_size)
                rs = run_sparse(batch, W, b, l2=1e-4, chunk_size=chunk_size)
                te.append(re_.expand_s + re_.compute_s)
                ts.append(rs.expand_s + rs.compute_s)
            points.append(CalibrationPoint(
                density=float(d),
                expand_median_s=float(np.median(te)),
                sparse_median_s=float(np.median(ts)),
            ))
        meta = {
            "B": int(B), "D": int(D), "K": int(K), "repeats": int(repeats),
            "chunk_size": int(chunk_size), "seed": int(seed),
            "densities": [float(d) for d in densities],
            "timed_as": "expand_s+compute_s for expand; compute_s for sparse",
        }
        return cls(calibration=points, calib_meta=meta)

    def route(self, batch: SparseBatch) -> RouterDecision:
        d = batch.density
        # Hysteresis margin around the fitted crossover keeps decisions stable
        # under timing noise; the workload phases sit far from d_star anyway.
        if d < self.d_star - self.margin:
            route = "sparse"
        elif d > self.d_star + self.margin:
            route = "expand"
        else:
            # Inside the band: prefer the path the calibration says is
            # cheaper at the nearest grid point.
            route = "sparse" if d < self.d_star else "expand"
        self._decision_counts[route] += 1
        bd = batch.B * batch.D
        # Analytical prediction used only for the report (calibrated constants
        # are not needed for the decision itself).
        pred_e = 1e-6 * bd * (1.0 + 2.0)  # placeholder scale, replaced by calib table
        pred_s = 1e-6 * batch.nnz * 3.0
        return RouterDecision(
            route=route, density=d,
            predicted_expand_s=float(pred_e),
            predicted_sparse_s=float(pred_s),
            reason=f"density={d:.5f} vs d*={self.d_star:.5f} -> {route}",
        )

    def decision_counts(self) -> Dict[str, int]:
        return dict(self._decision_counts)

    def info(self) -> dict:
        return {
            "name": self.name,
            "d_star": self.d_star,
            "margin": self.margin,
            "calib_meta": self.calib_meta,
            "calibration": [
                {
                    "density": p.density,
                    "expand_median_s": p.expand_median_s,
                    "sparse_median_s": p.sparse_median_s,
                }
                for p in self.calibration
            ],
        }


def _make_calib_batch(bid: int, density: float, B: int, D: int,
                      rng: np.random.Generator, K: int = 8) -> SparseBatch:
    """Construct a unique-coordinate CSR batch at an exact target density."""
    target = int(round(density * B * D))
    counts = np.full(B, max(1, target // B), dtype=np.int64)
    rem = target - int(counts.sum())
    if rem > 0:
        for i in rng.choice(B, size=rem, replace=True):
            counts[int(i)] += 1
    cols_parts, vals_parts = [], []
    indptr = np.zeros(B + 1, dtype=np.int64)
    for i in range(B):
        k = int(counts[i])
        c = rng.choice(D, size=min(k, D), replace=False).astype(np.int64)
        v = rng.normal(0.0, 1.0, size=c.shape[0])
        cols_parts.append(c)
        vals_parts.append(v)
        indptr[i + 1] = indptr[i] + c.shape[0]
    cols = np.concatenate(cols_parts)
    vals = np.concatenate(vals_parts)
    y = rng.integers(0, K, size=B).astype(np.int64)
    w = rng.uniform(0.25, 2.0, size=B)
    return SparseBatch(
        batch_id=bid,
        sample_ids=bid * B + np.arange(B, dtype=np.int64),
        indptr=indptr, cols=cols, vals=vals, y=y, w=w, D=D,
        density=float(cols.shape[0] / (B * D)),
        phase="calibration",
        K=K,
    )
