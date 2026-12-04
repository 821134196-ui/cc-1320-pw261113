"""The two compute paths and their mathematically equivalent kernels.

Both paths solve the same weighted multiclass logistic regression on a batch
with ``K`` classes:

.. math::
    Z = X W + b,\\quad P = \\mathrm{softmax}(Z),\\qquad
    G = \\frac{(P - Y_{onehot})\\odot w}{\\sum_j w_j}
    \\[2mm]
    \\nabla_W L = X^\\top G + \\lambda W,\\qquad
    \\nabla_b L = \\sum_i G_i

The **expand** path materialises ``X`` as a dense ``(B, D)`` array (the
"pre-expand sparse input" route) and uses dense GEMM products -- fast when
the batch is dense enough that BLAS amortises the ``B*D`` footprint.

The **sparse** path feeds CSR entries directly to per-class
``np.bincount`` accumulations (O(nnz) work, no ``B*D`` expansion) -- fast
for ultra-sparse batches.

Because they evaluate the same sums, losses, per-sample weights and gradients
agree to floating-point tolerance even when the router switches paths at a
sparsity mutation.  Execution is chunked over samples so a cancellation token
is checked at chunk boundaries, with identical chunking for both paths.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .sparse_data import SparseBatch


def softmax(Z: np.ndarray) -> np.ndarray:
    Z = Z - np.max(Z, axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def weighted_softmax_loss(
    P: np.ndarray, y: np.ndarray, w: np.ndarray, wsum: float,
    l2: float, W: np.ndarray,
) -> float:
    eps = 1e-12
    B = P.shape[0]
    logp = np.log(P[np.arange(B), y] + eps)
    loss = float(-(w * logp).sum() / wsum)
    if l2:
        loss += 0.5 * l2 * float(np.sum(W * W))
    return loss


@dataclass
class PathResult:
    route: str
    loss: float
    grad_W: np.ndarray          # (D, K)
    grad_b: np.ndarray          # (K,)
    weight_sum: float
    logits: np.ndarray          # (B, K)
    probs: np.ndarray          # (B, K)
    expand_s: float             # time spent materialising dense X (expand only)
    compute_s: float            # chunked forward+backward time
    temp_bytes: int
    nnz: int
    density: float
    max_abs_grad_diff_vs_other: Optional[float] = None


Checkpoint = Optional[Callable[[int, int], None]]
"""Called as ``checkpoint(batch_id, chunk_index)``; may raise CancelledError."""


def _check(checkpoint: Checkpoint, bid: int, ci: int) -> None:
    if checkpoint is not None:
        checkpoint(bid, ci)


def _weighted_grad_logits(P: np.ndarray, y: np.ndarray, w: np.ndarray,
                          wsum: float) -> np.ndarray:
    G = P.copy()
    G[np.arange(P.shape[0]), y] -= 1.0
    G *= (w / wsum)[:, None]
    return G


def run_expand(
    batch: SparseBatch,
    W: np.ndarray,
    b: np.ndarray,
    *,
    l2: float = 1e-4,
    chunk_size: int = 64,
    checkpoint: Checkpoint = None,
    bid: Optional[int] = None,
) -> PathResult:
    """Pre-expand to dense and run chunked dense forward/backward."""
    bid = batch.batch_id if bid is None else bid
    t0 = time.perf_counter()
    X = batch.to_dense()
    expand_s = time.perf_counter() - t0
    temp_bytes = int(X.nbytes)

    B, D = batch.B, batch.D
    K = W.shape[1]
    y, w = batch.y, batch.w
    wsum = float(w.sum())
    grad_W = np.zeros((D, K), dtype=np.float64)
    grad_b = np.zeros(K, dtype=np.float64)
    logits = np.zeros((B, K), dtype=np.float64)
    p_all = np.zeros((B, K), dtype=np.float64)

    t1 = time.perf_counter()
    for a in range(0, B, chunk_size):
        c = min(B, a + chunk_size)
        Xc = X[a:c]
        Zc = Xc @ W + b
        Pc = softmax(Zc)
        logits[a:c] = Zc
        p_all[a:c] = Pc
        Gc = _weighted_grad_logits(Pc, y[a:c], w[a:c], wsum)
        grad_W += Xc.T @ Gc
        grad_b += Gc.sum(axis=0)
        _check(checkpoint, bid, a // chunk_size)
    grad_W += l2 * W
    compute_s = time.perf_counter() - t1

    loss = weighted_softmax_loss(p_all, y, w, wsum, l2, W)
    return PathResult(
        route="expand", loss=loss, grad_W=grad_W, grad_b=grad_b,
        weight_sum=wsum, logits=logits, probs=p_all,
        expand_s=expand_s, compute_s=compute_s,
        temp_bytes=temp_bytes + int(grad_W.nbytes),
        nnz=batch.nnz, density=batch.density,
    )


def run_sparse(
    batch: SparseBatch,
    W: np.ndarray,
    b: np.ndarray,
    *,
    l2: float = 1e-4,
    chunk_size: int = 64,
    checkpoint: Checkpoint = None,
    bid: Optional[int] = None,
) -> PathResult:
    """Run forward/backward directly from CSR entries (O(nnz) per class)."""
    bid = batch.batch_id if bid is None else bid
    B, D = batch.B, batch.D
    K = W.shape[1]
    cols_all = batch.cols
    vals_all = batch.vals
    indptr = batch.indptr
    y, w = batch.y, batch.w
    wsum = float(w.sum())

    grad_W = np.zeros((D, K), dtype=np.float64)
    grad_b = np.zeros(K, dtype=np.float64)
    logits = np.zeros((B, K), dtype=np.float64)
    p_all = np.zeros((B, K), dtype=np.float64)
    temp_bytes = int(cols_all.nbytes + vals_all.nbytes + indptr.nbytes)

    t1 = time.perf_counter()
    k_idx = np.arange(K, dtype=np.int64)
    for a in range(0, B, chunk_size):
        c = min(B, a + chunk_size)
        n = c - a
        e0, e1 = int(indptr[a]), int(indptr[c])
        Zc = np.zeros((n, K), dtype=np.float64)
        if e1 > e0:
            cols_c = cols_all[e0:e1]
            vals_c = vals_all[e0:e1]
            counts = np.diff(indptr[a:c + 1])
            local_row = np.repeat(np.arange(n, dtype=np.int64), counts)
            ne = e1 - e0
            # Flatten the class dimension: one bincount per direction.
            # Forward: Z[r,k] = b[k] + sum_{e: row=r} v_e * W[col_e, k]
            fwd_index = (local_row[:, None] * K + k_idx[None, :]).ravel()
            fwd_w = (vals_c[:, None] * W[cols_c, :]).ravel()
            Zc = np.bincount(
                fwd_index, weights=fwd_w, minlength=n * K
            ).reshape(n, K).astype(np.float64) + b[None, :]
            Pc = softmax(Zc)
            Gc = _weighted_grad_logits(Pc, y[a:c], w[a:c], wsum)
            # Backward: grad_W[col,k] += sum_e v_e * G[row_e, k]
            bwd_index = (cols_c[:, None] * K + k_idx[None, :]).ravel()
            bwd_w = (vals_c[:, None] * Gc[local_row, :]).ravel()
            grad_W += np.bincount(
                bwd_index, weights=bwd_w, minlength=D * K
            ).reshape(D, K).astype(np.float64)
            temp_bytes += int(
                cols_c.nbytes + vals_c.nbytes + fwd_index.nbytes + fwd_w.nbytes
                + bwd_index.nbytes + bwd_w.nbytes + Zc.nbytes + Pc.nbytes + Gc.nbytes
            )
        else:
            Zc[:] = b
            Pc = softmax(Zc)
            Gc = _weighted_grad_logits(Pc, y[a:c], w[a:c], wsum)
        logits[a:c] = Zc
        p_all[a:c] = Pc
        grad_b += Gc.sum(axis=0)
        _check(checkpoint, bid, a // chunk_size)
    grad_W += l2 * W
    compute_s = time.perf_counter() - t1

    loss = weighted_softmax_loss(p_all, y, w, wsum, l2, W)
    return PathResult(
        route="sparse", loss=loss, grad_W=grad_W, grad_b=grad_b,
        weight_sum=wsum, logits=logits, probs=p_all,
        expand_s=0.0, compute_s=compute_s, temp_bytes=temp_bytes,
        nnz=batch.nnz, density=batch.density,
    )


def run_path(route: str, batch: SparseBatch, W: np.ndarray, b: np.ndarray, **kwargs) -> PathResult:
    if route == "expand":
        return run_expand(batch, W, b, **kwargs)
    if route == "sparse":
        return run_sparse(batch, W, b, **kwargs)
    raise ValueError(f"unknown route {route!r}")


def path_gradient_diff(a: PathResult, b_res: PathResult) -> dict:
    """Compare two results produced by different paths on the same batch/W."""
    gw = float(np.max(np.abs(a.grad_W - b_res.grad_W)))
    scale_g = max(1.0, float(np.max(np.abs(a.grad_W)) + np.max(np.abs(b_res.grad_W))))
    gw_rel = gw / scale_g
    gb = float(np.max(np.abs(a.grad_b - b_res.grad_b)))
    loss = abs(a.loss - b_res.loss)
    logit = float(np.max(np.abs(a.logits - b_res.logits)))
    wsum = abs(a.weight_sum - b_res.weight_sum)
    return {
        "grad_W_max_abs": gw,
        "grad_W_max_rel": gw_rel,
        "grad_b_abs": gb,
        "loss_abs": loss,
        "logits_max_abs": logit,
        "weight_sum_abs": wsum,
    }


def assert_paths_equivalent(
    batch: SparseBatch,
    W: np.ndarray,
    b: np.ndarray,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    chunk_size: int = 64,
) -> dict:
    """Run both paths and assert weighted gradients/weights agree.

    Returns the measured diff dictionary (so callers can record evidence).
    """
    de = run_expand(batch, W, b, chunk_size=chunk_size)
    ds = run_sparse(batch, W, b, chunk_size=chunk_size)
    diff = path_gradient_diff(de, ds)
    assert diff["weight_sum_abs"] == 0.0, diff
    assert np.allclose(de.grad_W, ds.grad_W, rtol=rtol, atol=atol), (
        f"grad_W mismatch: {diff}"
    )
    assert np.allclose(de.grad_b, ds.grad_b, rtol=rtol, atol=atol), diff
    assert np.isclose(de.loss, ds.loss, rtol=rtol, atol=atol), diff
    assert np.allclose(de.logits, ds.logits, rtol=rtol, atol=atol), diff
    return diff
