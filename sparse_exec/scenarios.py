"""Scenario construction: correctness/resilience verification and benchmark."""

from __future__ import annotations

import os
import resource
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np

from .executor import (
    BatchExecutor, CancelToken, CancelTrigger, RunReport, run_sequential,
)
from .ledger import SampleLedger
from .metrics import occupancy_metrics, write_series_csv, write_json
from .model import WeightedLogistic
from .router import DynamicRouter, FixedRouter, Router
from .sparse_data import BatchSource, FaultPlan, build_schedule


ARTIFACT_DIR = os.environ.get("SPARSE_EXEC_ARTIFACTS", "/workspace/artifacts")


# ---------------------------------------------------------------------------
# Scale presets
# ---------------------------------------------------------------------------

@dataclass
class Scale:
    name: str
    n_batches: int
    B: int
    D: int
    slots: int
    read_workers: int
    chunk_size: int
    io_delay: tuple
    seed: int = 1320
    K: int = 8

    def schedule(self):
        if self.name == "verify":
            return build_schedule(
                self.n_batches,
                phase_lengths=[6, 6, 6, 6],
                densities=[(0.60, 0.05), (0.004, 0.002),
                           (0.70, 0.04), (0.006, 0.002)],
            )
        if self.name == "quick":
            return build_schedule(
                self.n_batches,
                phase_lengths=[3, 3, 3, 3],
                densities=[(0.6, 0.05), (0.004, 0.002),
                           (0.7, 0.04), (0.006, 0.002)],
            )
        return build_schedule(self.n_batches)  # full mutation schedule


VERIFY_SCALE = Scale(
    name="verify", n_batches=24, B=64, D=2048, slots=2, read_workers=2,
    chunk_size=16, io_delay=(0.0005, 0.0015), seed=1320, K=8,
)

QUICK_SCALE = Scale(
    name="quick", n_batches=12, B=64, D=2048, slots=2, read_workers=2,
    chunk_size=16, io_delay=(0.0002, 0.0008), seed=1320, K=8,
)

# Full benchmark scale.  Compute kernels are real numpy work; the read stage
# adds a seeded per-batch media-latency model (local disk read of a batch
# file) so slot occupancy dynamics under the two policies are observable.
# slots=2 matches the container's cgroup CPU quota (200000/100000 = 2 CPUs)
# while BLAS/OMP thread pools are pinned to 1 in the entry scripts, so the
# executor's own slots are the only compute concurrency.  The dataset is
# preloaded once outside the timed region (peak RSS well under the 4 GiB
# memory.max cap); per-batch reader latency is still simulated.
FULL_SCALE = Scale(
    name="full", n_batches=96, B=256, D=16384, slots=2, read_workers=2,
    chunk_size=64, io_delay=(0.004, 0.010), seed=1320, K=8,
)


def make_source(scale: Scale) -> BatchSource:
    return BatchSource(
        n_batches=scale.n_batches, B=scale.B, D=scale.D, K=scale.K,
        seed=scale.seed, schedule=scale.schedule(),
    )


def make_router(policy: str, scale: Scale, *, calibrate: bool = True) -> Router:
    if policy == "fixed_expand":
        return FixedRouter("expand")
    if policy == "fixed_sparse":
        return FixedRouter("sparse")
    if policy == "dynamic":
        if calibrate:
            cal_B = min(128, scale.B)
            cal_D = min(4096, scale.D)
            return DynamicRouter.calibrate(
                B=cal_B, D=cal_D, K=scale.K, seed=scale.seed + 7, repeats=4,
                chunk_size=min(64, max(8, scale.chunk_size)),
            )
        return DynamicRouter()
    raise ValueError(f"unknown policy {policy!r}")


def demo_fault_plan(n_batches: int) -> FaultPlan:
    """Scripted, always-recoverable read faults spread across the schedule."""
    return FaultPlan(failures={
        3: {1},
        7: {1, 2},
        n_batches // 2 + 1: {1},
        n_batches - 2: {1, 2, 3},
    }, max_attempts=6, backoff_s=0.001)


# ---------------------------------------------------------------------------
# Verification scenario: mutation + read failure + mid-batch cancel/resume
# ---------------------------------------------------------------------------

def run_resilience_scenario(
    scale: Scale = VERIFY_SCALE,
    *,
    cancel_target: Optional[int] = 10,
    cross_check: bool = True,
    artifact_dir: str = ARTIFACT_DIR,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run the full fault/cancel/resume verification and return evidence."""
    log: List[str] = []

    def emit(msg: str) -> None:
        log.append(msg)
        if verbose:
            print(msg, flush=True)

    source = make_source(scale)
    ledger = SampleLedger(source.n_batches, source.B)
    model = WeightedLogistic(source.D, K=source.K, lr=0.2, seed=0)
    router = make_router("dynamic", scale)
    fault_plan = demo_fault_plan(source.n_batches)

    # ---- Phase 1: interrupted run with a deterministic mid-batch cancel ---
    token1 = CancelToken()
    trigger = CancelTrigger(cancel_target, token1) if cancel_target is not None else None
    ex1 = BatchExecutor(
        source, model, router, ledger,
        name="verify-run1-interrupted", slots=scale.slots,
        read_workers=scale.read_workers, chunk_size=scale.chunk_size,
        io_delay=scale.io_delay, fault_plan=fault_plan,
        token=token1, trigger=trigger, cross_check=cross_check,
        sample_interval=0.002,
    )
    t_start = time.perf_counter()
    rep1 = ex1.run()
    run1_wall = time.perf_counter() - t_start
    emit(f"[run1] status={rep1.status} wall={run1_wall:.3f}s "
         f"committed={len(rep1.committed_bids)} "
         f"cancelled_batches={rep1.cancelled_bids} "
         f"read_failures={len(rep1.read_failure_events)} "
         f"trigger_fired={trigger.fired if trigger else None} "
         f"at_chunk={trigger.fired_at_chunk if trigger else None}")
    assert rep1.status == "cancelled", f"expected cancelled run, got {rep1.status}: {rep1.fatal_error}"
    assert trigger is not None and trigger.fired, "mid-batch cancel trigger never fired"
    assert cancel_target in rep1.cancelled_bids, (
        f"target batch {cancel_target} not recorded cancelled: {rep1.cancelled_bids}")
    assert len(rep1.read_failure_events) > 0, "no read failures were injected/observed"
    audit_mid = ledger.audit()
    emit(f"[run1] ledger after cancel: committed_batches={audit_mid['committed_batch_count']} "
         f"missing={audit_mid['missing_count']} samples")
    assert not audit_mid["ok"], "ledger should be incomplete after cancellation"

    # ---- Phase 2: resume over the same ledger/model with a fresh token ----
    pending = ledger.pending_batches()
    emit(f"[resume] pending batches={pending}")
    token2 = CancelToken()
    ex2 = BatchExecutor(
        source, model, router, ledger,
        name="verify-run2-resume", slots=scale.slots,
        read_workers=scale.read_workers, chunk_size=scale.chunk_size,
        io_delay=scale.io_delay, fault_plan=fault_plan,
        token=token2, cross_check=cross_check, sample_interval=0.002,
    )
    t_start = time.perf_counter()
    rep2 = ex2.run(bids=pending)
    run2_wall = time.perf_counter() - t_start
    emit(f"[resume] status={rep2.status} wall={run2_wall:.3f}s "
         f"committed_this_run={len(rep2.committed_bids)} "
         f"read_failures={len(rep2.read_failure_events)} "
         f"cross_check_seen={rep2.cross_check_seen} max_rel_err={rep2.cross_check_max_rel:.2e}")
    assert rep2.status == "completed", f"resume did not complete: {rep2.status} {rep2.fatal_error}"

    audit = ledger.audit()
    emit(f"[audit] {audit['committed_samples']}/{audit['total_samples']} samples committed, "
         f"missing={audit['missing_count']}, duplicated={audit['duplicated_count']}, "
         f"batches={audit['committed_batch_count']}/{source.n_batches}")
    assert audit["ok"], f"ledger audit failed: {audit}"

    # ---- Route-switch consistency evidence ---------------------------------
    all_timeline = {t.bid: t for t in rep1.timeline + rep2.timeline}
    routes_seen = sorted({t.route for t in all_timeline.values() if t.route})
    switches = sum(
        1 for b in range(1, source.n_batches)
        if all_timeline.get(b) and all_timeline.get(b - 1)
        and all_timeline[b].route != all_timeline[b - 1].route
    )
    max_cross = max(rep1.cross_check_max_rel, rep2.cross_check_max_rel)
    cross_seen = rep1.cross_check_seen + rep2.cross_check_seen
    emit(f"[routes] routes used={routes_seen} adjacent switches={switches} "
         f"shadow-crosschecks={cross_seen} max_grad_rel_err={max_cross:.2e}")
    assert set(routes_seen) == {"expand", "sparse"}, "dynamic router did not use both paths"
    assert switches >= 1, "no path switch observed across the mutation schedule"
    assert cross_seen > 0 and max_cross <= 1e-7, f"path gradient mismatch too large: {max_cross}"

    # ---- Deterministic end-to-end path parity (sequential reference) ------
    parity = sequential_path_parity(scale)
    emit(f"[parity] sequential dynamic vs fixed-expand final W max abs diff="
         f"{parity['W_max_abs_diff']:.3e} rel={parity['W_max_rel_diff']:.3e} "
         f"loss_series_max_abs={parity['loss_max_abs_diff']:.3e}")
    assert parity["W_max_rel_diff"] < 1e-8, parity
    assert parity["loss_max_abs_diff"] < 1e-8, parity

    # ---- Kernel equivalence sweep across mutation densities ----------------
    sweep = equivalence_sweep(scale)
    emit(f"[kernel-sweep] {sweep['cases']} density cases, "
         f"worst grad_W rel err={sweep['worst_grad_rel']:.3e}, "
         f"worst loss abs={sweep['worst_loss_abs']:.3e}")
    assert sweep["worst_grad_rel"] < 1e-9, sweep

    os.makedirs(artifact_dir, exist_ok=True)
    report = {
        "scale": asdict(scale),
        "run1": {k: getattr(rep1, k) for k in ("status", "wall_s", "committed_bids",
                                                "cancelled_bids", "failed_bids",
                                                "cross_check_max_rel", "cross_check_seen")},
        "run2": {k: getattr(rep2, k) for k in ("status", "wall_s", "committed_bids",
                                                "cancelled_bids", "failed_bids",
                                                "cross_check_max_rel", "cross_check_seen")},
        "trigger_fired": trigger.fired if trigger else False,
        "trigger_chunk": trigger.fired_at_chunk if trigger else None,
        "audit": audit,
        "routes_seen": routes_seen,
        "route_switches": switches,
        "cross_check": {"cases": cross_seen, "max_grad_rel_err": max_cross},
        "sequential_parity": parity,
        "equivalence_sweep": sweep,
        "log": log,
    }
    write_json(report, os.path.join(artifact_dir, "verification_report.json"))
    return report


def sequential_path_parity(scale: Scale) -> Dict[str, float]:
    """Two deterministic sequential runs: dynamic routing vs all-expand."""
    src_a = make_source(scale)
    src_b = make_source(scale)
    m_dyn = WeightedLogistic(src_a.D, K=src_a.K, lr=0.2, seed=0)
    m_exp = WeightedLogistic(src_b.D, K=src_b.K, lr=0.2, seed=0)
    r_dyn = make_router("dynamic", scale)
    r_exp = FixedRouter("expand")
    led_a = run_sequential(src_a, m_dyn, r_dyn, chunk_size=scale.chunk_size)
    led_b = run_sequential(src_b, m_exp, r_exp, chunk_size=scale.chunk_size)
    Wd, bd = m_dyn.snapshot()
    We, be = m_exp.snapshot()
    W_abs = float(np.max(np.abs(Wd - We)))
    W_rel = float(W_abs / max(1.0, np.max(np.abs(We))))
    loss_d = [c.loss for c in led_a.commits]
    loss_e = [c.loss for c in led_b.commits]
    loss_diff = float(max(abs(a - b) for a, b in zip(loss_d, loss_e)))
    return {
        "W_max_abs_diff": W_abs,
        "W_max_rel_diff": W_rel,
        "b_abs_diff": float(np.max(np.abs(bd - be))),
        "loss_max_abs_diff": loss_diff,
        "dynamic_route_counts": r_dyn.decision_counts(),
        "final_loss_dynamic": loss_d[-1],
        "final_loss_expand": loss_e[-1],
    }


def equivalence_sweep(scale: Scale) -> Dict[str, object]:
    """Direct dense-vs-sparse equivalence over mutation density extremes."""
    from .kernels import assert_paths_equivalent
    from .router import _make_calib_batch

    rng = np.random.default_rng(4242)
    K = scale.K
    W = rng.normal(0.0, 0.1, size=(scale.D, K))
    b = rng.normal(0.0, 0.1, size=K)
    densities = [0.0005, 0.002, 0.008, 0.02, 0.08, 0.25, 0.55, 0.85]
    worst_rel = 0.0
    worst_loss = 0.0
    cases = 0
    for i, d in enumerate(densities):
        B = min(scale.B, 48)
        D = scale.D if scale.D <= 2048 else 2048
        batch = _make_calib_batch(100 + i, d, B, D, rng, K=K)
        # Inject zero-weight samples to exercise weight handling.
        batch.w[0] = 0.0
        batch.w[B // 3] = 0.0
        diff = assert_paths_equivalent(
            batch, W[:D, :], b, rtol=1e-9, atol=1e-11,
            chunk_size=min(16, scale.chunk_size),
        )
        worst_rel = max(worst_rel, diff["grad_W_max_rel"])
        worst_loss = max(worst_loss, diff["loss_abs"])
        cases += 1
    return {"cases": cases, "worst_grad_rel": worst_rel, "worst_loss_abs": worst_loss}


# ---------------------------------------------------------------------------
# Benchmark: one policy per process
# ---------------------------------------------------------------------------

def run_policy_benchmark(
    policy: str,
    scale: Scale = FULL_SCALE,
    *,
    artifact_dir: str = ARTIFACT_DIR,
    repeats: int = 1,
) -> Dict[str, object]:
    """Run one routing policy end-to-end (clean workload, no faults)."""
    os.makedirs(artifact_dir, exist_ok=True)
    raw_dir = os.path.join(artifact_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    # Dataset setup: materialise the deterministic sparse records once.
    # This is data preparation (equivalent to having the local dataset ready),
    # NOT part of the measured executor run; the reader stage still models
    # per-batch media latency via io_delay.
    source = make_source(scale)
    t_pre = time.perf_counter()
    preloaded_nnz = source.preload()
    preload_s = time.perf_counter() - t_pre

    best: Optional[RunReport] = None
    best_summary: Optional[dict] = None
    for rep_i in range(repeats):
        model = WeightedLogistic(source.D, K=source.K, lr=0.2, seed=0)
        router = make_router(policy, scale)
        ledger = SampleLedger(source.n_batches, source.B)
        ex = BatchExecutor(
            source, model, router, ledger,
            name=f"bench-{policy}-{rep_i}", slots=scale.slots,
            read_workers=scale.read_workers, chunk_size=scale.chunk_size,
            io_delay=scale.io_delay, fault_plan=None, cross_check=False,
            sample_interval=0.004, max_ready_queue=max(8, scale.slots * 2),
        )
        t0 = time.perf_counter()
        report = ex.run()
        elapsed = time.perf_counter() - t0
        assert report.status == "completed", f"{policy} failed: {report.status} {report.fatal_error}"
        assert ledger.audit()["ok"], f"{policy} ledger incomplete: {ledger.audit()}"
        summary = occupancy_metrics(report)
        summary["policy"] = policy
        summary["process_elapsed_s"] = round(elapsed, 6)
        summary["preload_s"] = round(preload_s, 3)
        summary["preloaded_nnz"] = preloaded_nnz
        summary["repeat"] = rep_i
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        summary["peak_rss_mb"] = round(rss_kb / 1024.0, 2)
        csv_path = os.path.join(artifact_dir, f"occupancy_{policy}.csv")
        write_series_csv(report, csv_path)
        summary["series_csv"] = csv_path
        summary["timeline_csv"] = os.path.join(artifact_dir, f"timeline_{policy}_timeline.csv")
        raw_path = os.path.join(raw_dir, f"{policy}_{rep_i}.json")
        write_json({
            "policy": policy,
            "scale": asdict(scale),
            "summary": summary,
            "report": report.to_dict(),
        }, raw_path)
        if best_summary is None or summary["makespan_s"] < best_summary["makespan_s"]:
            best, best_summary = report, summary

    assert best is not None and best_summary is not None
    out_json = os.path.join(raw_dir, f"{policy}.json")
    write_json({"policy": policy, "scale": asdict(scale), "summary": best_summary}, out_json)
    print(f"[{policy}] makespan={best_summary['makespan_s']:.3f}s "
          f"util={best_summary['slot_utilization']:.3f} "
          f"mean_busy={best_summary['sampled_mean_busy_slots']:.2f}/"
          f"{scale.slots} routes={best_summary['routes']} "
          f"rss={best_summary['peak_rss_mb']:.0f}MB", flush=True)
    return best_summary
