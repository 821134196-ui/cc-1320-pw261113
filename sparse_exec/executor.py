"""Local training-task executor with two paths sharing finite worker slots.

Pipeline
--------
::

    BatchSource ──► Reader threads (read/decode + fault retry)
                       │  bounded ready queue (back-pressure)
                       ▼
              N shared compute slots  ◄── both ``expand`` and ``sparse``
                       │  BatchOutcome (gradient on a W snapshot)
                       ▼
              Ordered committer thread ──► WeightedLogistic + SampleLedger

The N slots are ordinary worker threads pulling from one shared queue; both
routes run as the same kind of job on those slots, so the two paths contend
for exactly the same finite capacity.  Slot occupancy is tracked with a
counter and sampled by a background thread for the occupancy report.

Reliability semantics
--------------------
* Read failures are scripted via :class:`~sparse_exec.sparse_data.FaultPlan`
  and retried (idempotent source records).
* :class:`CancelToken` is checked at chunk boundaries inside both kernels and
  at queue waits; a cancelled batch never commits and its ledger entries
  return to ``pending``.
* Commit is idempotent per batch and applied in batch-id order by a single
  committer; a resumed executor over the same ledger completes exactly the
  missing batches.  The ledger audit proves every sample is committed once.
"""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field, asdict
from queue import Empty, Full, Queue
from typing import Callable, Dict, List, Optional

import numpy as np

from .kernels import PathResult, run_path, path_gradient_diff
from .ledger import SampleLedger
from .model import WeightedLogistic
from .router import Router, FixedRouter
from .sparse_data import BatchSource, ReadError, SparseBatch, FaultPlan


class CancelledError(RuntimeError):
    """Raised at a cancellation checkpoint."""


class CancelToken:
    def __init__(self) -> None:
        self._ev = threading.Event()
        self.reason: Optional[str] = None

    def cancel(self, reason: str = "cancelled") -> None:
        self.reason = reason
        self._ev.set()

    @property
    def cancelled(self) -> bool:
        return self._ev.is_set()

    def check(self) -> None:
        if self._ev.is_set():
            raise CancelledError(self.reason or "cancelled")

    def wait(self, timeout: float) -> bool:
        return self._ev.wait(timeout)


class CancelTrigger:
    """Cancel the token the first time ``target_bid`` reaches a checkpoint.

    This produces a deterministic *mid-batch* cancellation (the target
    batch has already done part of its chunked compute).
    """

    def __init__(self, target_bid: int, token: CancelToken,
                 reason: Optional[str] = None) -> None:
        self.target_bid = int(target_bid)
        self.token = token
        self.reason = reason or f"mid-batch cancel trigger at batch {target_bid}"
        self.fired = False
        self.fired_at_chunk: Optional[int] = None
        self._lock = threading.Lock()

    def checkpoint(self, bid: int, chunk_index: int) -> None:
        if bid == self.target_bid and not self.fired:
            with self._lock:
                if not self.fired:
                    self.fired = True
                    self.fired_at_chunk = chunk_index
                    self.token.cancel(f"{self.reason} (chunk {chunk_index})")
        self.token.check()


@dataclass
class BatchTiming:
    bid: int
    phase: str = ""
    density: float = 0.0
    route: Optional[str] = None
    enqueue_t: Optional[float] = None
    read_start_t: Optional[float] = None
    read_end_t: Optional[float] = None
    read_s: float = 0.0
    read_attempts: int = 0
    slot_start_t: Optional[float] = None
    slot_end_t: Optional[float] = None
    wait_s: float = 0.0
    expand_s: float = 0.0
    compute_s: float = 0.0
    slot_total_s: float = 0.0
    commit_t: Optional[float] = None
    status: str = "queued"
    loss: Optional[float] = None
    grad_norm: Optional[float] = None
    cross_max_rel: Optional[float] = None
    cross_max_abs: Optional[float] = None
    error: Optional[str] = None


@dataclass
class _ReadyJob:
    batch: SparseBatch
    read_s: float
    read_attempts: int
    enqueue_t: float


@dataclass
class _Outcome:
    bid: int
    result: PathResult
    route: str
    cross: Optional[dict] = None


@dataclass
class RunReport:
    name: str
    status: str
    wall_s: float
    bids: List[int]
    committed_bids: List[int] = field(default_factory=list)
    cancelled_bids: List[int] = field(default_factory=list)
    failed_bids: List[int] = field(default_factory=list)
    read_failure_events: List[dict] = field(default_factory=list)
    timeline: List[BatchTiming] = field(default_factory=list)
    occupancy_samples: List[tuple] = field(default_factory=list)
    slots: int = 1
    sampler_interval_s: float = 0.005
    peak_busy: int = 0
    mean_busy: float = 0.0
    fatal_error: Optional[str] = None
    token_reason: Optional[str] = None
    router_info: dict = field(default_factory=dict)
    cross_check_max_rel: float = 0.0
    cross_check_seen: int = 0
    ledger_audit: Optional[dict] = None
    run_index: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        # occupancy samples stay as [t, busy, qdepth, reader_busy] lists
        d["occupancy_samples"] = [list(s) for s in self.occupancy_samples]
        return d


class BatchExecutor:
    def __init__(
        self,
        source: BatchSource,
        model: WeightedLogistic,
        router: Router,
        ledger: Optional[SampleLedger] = None,
        *,
        name: str = "executor",
        slots: int = 4,
        read_workers: int = 2,
        chunk_size: int = 64,
        io_delay: tuple[float, float] = (0.001, 0.004),
        io_seed: int = 20241204,
        fault_plan: Optional[FaultPlan] = None,
        token: Optional[CancelToken] = None,
        trigger: Optional[CancelTrigger] = None,
        cross_check: bool = False,
        cross_rtol: float = 1e-8,
        sample_interval: float = 0.005,
        max_ready_queue: int = 8,
        join_timeout: float = 15.0,
    ) -> None:
        self.source = source
        self.model = model
        self.router = router
        self.ledger = ledger or SampleLedger(source.n_batches, source.B)
        self.name = name
        self.slots = max(1, int(slots))
        self.read_workers = max(1, int(read_workers))
        self.chunk_size = int(chunk_size)
        self.io_delay = io_delay
        self.io_rng = np.random.default_rng(io_seed)
        self.fault_plan = fault_plan
        self.token = token or CancelToken()
        self.trigger = trigger
        self.cross_check = cross_check
        self.cross_rtol = cross_rtol
        self.sample_interval = float(sample_interval)
        self.max_ready_queue = int(max_ready_queue)
        self.join_timeout = float(join_timeout)

        self.t0 = 0.0
        self._stop = threading.Event()
        self._sampler_stop = threading.Event()
        self.all_committed = threading.Event()
        self._busy = 0
        self._reader_busy = 0
        self.peak_busy = 0
        self._slot_lock = threading.Lock()
        self.timeline: Dict[int, BatchTiming] = {}
        self.occupancy_samples: List[tuple] = []
        self.fatal: Optional[BaseException] = None
        self._cross_max_rel = 0.0
        self._cross_max_abs = 0.0
        self._cross_seen = 0

    # ---- slot accounting ---------------------------------------------------
    def _enter_slot(self) -> float:
        with self._slot_lock:
            self._busy += 1
            if self._busy > self.peak_busy:
                self.peak_busy = self._busy
        return time.perf_counter()

    def _exit_slot(self) -> None:
        with self._slot_lock:
            self._busy -= 1

    def _checkpoint(self, bid: int, chunk_index: int) -> None:
        if self.trigger is not None:
            self.trigger.checkpoint(bid, chunk_index)
        self.token.check()

    def _rel(self, t: float) -> float:
        return t - self.t0

    # ---- occupancy sampler -------------------------------------------------
    def _sample_loop(self) -> None:
        while not self._sampler_stop.is_set():
            with self._slot_lock:
                busy = self._busy
                rb = self._reader_busy
            qd = self._ready_q.qsize() if hasattr(self, "_ready_q") else 0
            self.occupancy_samples.append((
                time.perf_counter() - self.t0, busy, qd, rb,
            ))
            self._sampler_stop.wait(self.sample_interval)

    # ---- reader stage ------------------------------------------------------
    def _reader_loop(self, bid_q: Queue) -> None:
        while True:
            try:
                bid = bid_q.get(timeout=0.05)
            except Empty:
                if self._stop.is_set() or self.token.cancelled:
                    return
                continue
            if bid is None:
                return
            timing = self.timeline.get(bid)
            if timing is None:
                timing = BatchTiming(bid=bid)
                self.timeline[bid] = timing
            try:
                self._reader_busy_inc()
                self._read_one(bid, timing)
            except CancelledError:
                timing.status = "cancelled"
                self.ledger.mark_interrupted(bid, "cancelled during read")
                return
            except Exception as exc:  # read failure exhausted / unexpected
                timing.status = "failed"
                timing.error = f"{type(exc).__name__}: {exc}"
                self.ledger.mark_failed(bid, timing.error)
                self.fatal = exc
                self._stop.set()
                return
            finally:
                self._reader_busy_dec()

    def _reader_busy_inc(self) -> None:
        with self._slot_lock:
            self._reader_busy += 1

    def _reader_busy_dec(self) -> None:
        with self._slot_lock:
            self._reader_busy -= 1

    def _read_one(self, bid: int, timing: BatchTiming) -> None:
        timing.read_start_t = self._rel(time.perf_counter())
        attempt = 0
        last_err: Optional[Exception] = None
        max_attempts = self.fault_plan.max_attempts if self.fault_plan else 1
        while True:
            attempt = self.ledger.begin_read_attempt(bid)
            timing.read_attempts = attempt
            # Simulated media/IO wait (interruptible by cancellation).
            if self.io_delay and self.io_delay[1] > 0:
                delay = float(self.io_rng.uniform(self.io_delay[0], self.io_delay[1]))
                if self.token.wait(delay):
                    raise CancelledError(self.token.reason or "cancelled during read io")
            # Deterministic decode/generation (real CPU work in the reader).
            tg = time.perf_counter()
            batch = self.source.make_batch(bid)
            decode_s = time.perf_counter() - tg
            timing.phase = batch.phase
            timing.density = batch.density
            # Scripted fault after the (simulated) read.
            if self.fault_plan is not None:
                try:
                    self.fault_plan.maybe_fail(bid, attempt)
                except ReadError as exc:
                    last_err = exc
                    self.ledger.record_read_failure(bid, attempt, str(exc))
                    if attempt >= max_attempts:
                        raise
                    # Retry backoff, interruptible.
                    if self.token.wait(self.fault_plan.backoff_s * attempt):
                        raise CancelledError("cancelled during read retry backoff")
                    continue
            timing.read_s = decode_s + (timing.read_s if attempt > 1 else 0.0)
            timing.read_end_t = self._rel(time.perf_counter())
            self.ledger.mark_read_ok(bid, timing.read_s)
            job = _ReadyJob(batch=batch, read_s=timing.read_s,
                            read_attempts=attempt, enqueue_t=time.perf_counter())
            # Bounded enqueue with cancellation awareness (back-pressure).
            while True:
                try:
                    self._ready_q.put(job, timeout=0.05)
                    timing.enqueue_t = self._rel(job.enqueue_t)
                    return
                except Full:
                    self.token.check()
                    if self._stop.is_set():
                        return

    # ---- compute slot workers ---------------------------------------------
    def _worker_loop(self) -> None:
        while True:
            try:
                job = self._ready_q.get(timeout=0.02)
            except Empty:
                if self._stop.is_set() or self.token.cancelled:
                    return
                continue
            if job is None:
                return
            self._process_job(job)

    def _process_job(self, job: _ReadyJob) -> None:
        batch = job.batch
        bid = batch.batch_id
        timing = self.timeline.setdefault(bid, BatchTiming(bid=bid))
        timing.phase = batch.phase
        timing.density = batch.density
        t_enter = self._enter_slot()
        timing.slot_start_t = self._rel(t_enter)
        timing.wait_s = max(0.0, t_enter - job.enqueue_t)
        self.ledger.mark_computing(bid)
        outcome: Optional[_Outcome] = None
        try:
            decision = self.router.route(batch)
            timing.route = decision.route
            # Snapshot parameters so concurrent commits cannot race the
            # kernels; both paths are always evaluated against the same
            # snapshot in a cross-check.
            W_snap = self.model.W.copy()
            b_snap = self.model.b.copy()

            result = run_path(
                decision.route, batch, W_snap, b_snap,
                l2=self.model.l2, chunk_size=self.chunk_size,
                checkpoint=self._checkpoint, bid=bid,
            )
            timing.expand_s = result.expand_s
            timing.compute_s = result.compute_s
            timing.loss = result.loss
            timing.grad_norm = float(np.linalg.norm(result.grad_W))

            cross = None
            if self.cross_check:
                other = "sparse" if decision.route == "expand" else "expand"
                alt = run_path(
                    other, batch, W_snap, b_snap,
                    l2=self.model.l2, chunk_size=self.chunk_size,
                )
                cross = path_gradient_diff(result, alt)
                self._cross_seen += 1
                self._cross_max_rel = max(self._cross_max_rel, cross["grad_W_max_rel"])
                self._cross_max_abs = max(self._cross_max_abs, cross["grad_W_max_abs"])
                timing.cross_max_rel = cross["grad_W_max_rel"]
                timing.cross_max_abs = cross["grad_W_max_abs"]
                tol = self.cross_rtol
                if not (
                    cross["grad_W_max_rel"] <= tol
                    and cross["weight_sum_abs"] == 0.0
                    and cross["loss_abs"] <= 1e-8
                ):
                    raise AssertionError(
                        f"path mismatch on batch {bid} route={decision.route}: {cross}"
                    )

            outcome = _Outcome(bid=bid, result=result, route=decision.route, cross=cross)
            self._commit_q.put(outcome)
        except CancelledError as exc:
            timing.status = "cancelled"
            timing.error = f"CancelledError: {exc}"
            self.ledger.mark_interrupted(bid, str(exc))
        except Exception as exc:  # noqa: BLE001 - recorded for the report
            timing.status = "failed"
            timing.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}"
            self.ledger.mark_failed(bid, timing.error)
            self.fatal = exc
            self._stop.set()
        finally:
            t_exit = time.perf_counter()
            self._exit_slot()
            timing.slot_end_t = self._rel(t_exit)
            timing.slot_total_s = max(0.0, t_exit - t_enter)

    # ---- ordered committer -------------------------------------------------
    def _committer_loop(self, ordered_bids: List[int]) -> None:
        idx = 0
        pending: Dict[int, _Outcome] = {}
        while idx < len(ordered_bids):
            if self._stop.is_set() or self.token.cancelled:
                return
            try:
                out = self._commit_q.get(timeout=0.02)
                pending[out.bid] = out
            except Empty:
                out = None
            # Apply everything that is now at the head of the order.
            while idx < len(ordered_bids) and ordered_bids[idx] in pending:
                bid = ordered_bids[idx]
                outcome = pending.pop(bid)
                if self.token.cancelled or self._stop.is_set():
                    # Stop committing; leave uncommitted work for resume.
                    return
                res = outcome.result
                self.model.apply(res.grad_W, res.grad_b)
                committed = self.ledger.commit_batch(
                    bid, outcome.route, res.loss, float(np.linalg.norm(res.grad_W))
                )
                timing = self.timeline.get(bid)
                if timing is not None:
                    timing.commit_t = self._rel(time.perf_counter())
                    if committed:
                        timing.status = "committed"
                idx += 1
        self.all_committed.set()

    # ---- public run --------------------------------------------------------
    def run(self, bids: Optional[List[int]] = None) -> RunReport:
        if bids is None:
            bids = list(range(self.source.n_batches))
        bids = sorted(int(b) for b in bids)
        if not bids:
            return self._build_report("completed", 0.0, bids)

        self.t0 = time.perf_counter()
        self._stop.clear()
        self._sampler_stop.clear()
        self.all_committed.clear()
        self._busy = 0
        self._reader_busy = 0
        self.peak_busy = 0
        self.occupancy_samples = []
        self.fatal = None
        self._cross_max_rel = 0.0
        self._cross_max_abs = 0.0
        self._cross_seen = 0

        self._bid_q: Queue = Queue()
        for b in bids:
            self._bid_q.put(b)
        for _ in range(self.read_workers):
            self._bid_q.put(None)
        self._ready_q: Queue = Queue(maxsize=self.max_ready_queue)
        self._commit_q: Queue = Queue()

        sampler = threading.Thread(target=self._sample_loop, name="occ-sampler", daemon=True)
        committer = threading.Thread(
            target=self._committer_loop, args=(bids,), name="committer", daemon=True
        )
        readers = [
            threading.Thread(target=self._reader_loop, args=(self._bid_q,),
                             name=f"reader-{i}", daemon=True)
            for i in range(self.read_workers)
        ]
        workers = [
            threading.Thread(target=self._worker_loop, name=f"slot-{i}", daemon=True)
            for i in range(self.slots)
        ]

        sampler.start()
        committer.start()
        for t in readers:
            t.start()
        for t in workers:
            t.start()

        wall_start = self.t0
        try:
            while not self.all_committed.wait(0.05):
                if self.fatal is not None:
                    break
                if self.token.cancelled:
                    break
        except KeyboardInterrupt:  # pragma: no cover
            self.token.cancel("keyboard interrupt")

        wall_s = time.perf_counter() - wall_start
        status = self._shutdown(wall_s, workers, readers, committer)
        return self._build_report(status, wall_s, bids)

    def _shutdown(self, wall_s: float, workers: List[threading.Thread],
                  readers: List[threading.Thread],
                  committer: threading.Thread) -> str:
        self._stop.set()
        # Let cancellation checkpoints abort in-flight chunked work.
        deadline = time.perf_counter() + self.join_timeout
        for t in workers:
            remaining = max(0.1, deadline - time.perf_counter())
            t.join(timeout=remaining)
        # Unblock any worker parked on the ready queue with sentinels.
        for _ in workers:
            try:
                self._ready_q.put_nowait(None)
            except Full:
                pass
        for t in workers:
            t.join(timeout=2.0)
        for t in readers:
            t.join(timeout=2.0)
        self._sampler_stop.set()
        sampler_alive = any(t.is_alive() for t in workers)
        if self.fatal is not None:
            status = "failed"
        elif self.token.cancelled and not self.all_committed.is_set():
            status = "cancelled"
        elif self.all_committed.is_set() and not sampler_alive:
            status = "completed"
        elif self.all_committed.is_set():
            status = "completed"
        else:
            status = "cancelled" if self.token.cancelled else "failed"
        committer.join(timeout=2.0)
        return status

    def _build_report(self, status: str, wall_s: float, bids: List[int]) -> RunReport:
        timeline = [self.timeline[b] for b in sorted(self.timeline)]
        committed = self.ledger.committed_batches
        cancelled = [t.bid for t in timeline if t.status == "cancelled"]
        failed = [t.bid for t in timeline if t.status == "failed"]
        n = max(1, len(self.occupancy_samples))
        mean_busy = float(np.mean([s[1] for s in self.occupancy_samples])) if self.occupancy_samples else 0.0
        return RunReport(
            name=self.name,
            status=status,
            wall_s=float(wall_s),
            bids=list(bids),
            committed_bids=committed,
            cancelled_bids=cancelled,
            failed_bids=failed,
            read_failure_events=self.ledger.read_failure_events(),
            timeline=timeline,
            occupancy_samples=list(self.occupancy_samples),
            slots=self.slots,
            sampler_interval_s=self.sample_interval,
            peak_busy=int(self.peak_busy),
            mean_busy=mean_busy,
            fatal_error=(f"{type(self.fatal).__name__}: {self.fatal}" if self.fatal else None),
            token_reason=self.token.reason,
            router_info=self.router.info(),
            cross_check_max_rel=self._cross_max_rel,
            cross_check_seen=self._cross_seen,
            ledger_audit=self.ledger.audit(),
        )


# ---------------------------------------------------------------------------
# Deterministic single-threaded reference trainer (path-parity baseline)
# ---------------------------------------------------------------------------

def run_sequential(
    source: BatchSource,
    model: WeightedLogistic,
    router: Router,
    ledger: Optional[SampleLedger] = None,
    *,
    bids: Optional[List[int]] = None,
    chunk_size: int = 64,
    fault_plan: Optional[FaultPlan] = None,
) -> SampleLedger:
    """Process batches strictly in order, applying each update immediately.

    This is the deterministic reference used to prove that routing choices
    (expand vs sparse) do not change the training outcome end-to-end.
    """
    ledger = ledger or SampleLedger(source.n_batches, source.B)
    if bids is None:
        bids = list(range(source.n_batches))
    for bid in bids:
        attempt = 0
        while True:
            attempt = ledger.begin_read_attempt(bid)
            batch = source.make_batch(bid)
            if fault_plan is not None:
                try:
                    fault_plan.maybe_fail(bid, attempt)
                except ReadError as exc:
                    ledger.record_read_failure(bid, attempt, str(exc))
                    continue
            break
        ledger.mark_read_ok(bid, 0.0)
        ledger.mark_computing(bid)
        decision = router.route(batch)
        result = run_path(
            decision.route, batch, model.W, model.b,
            l2=model.l2, chunk_size=chunk_size,
        )
        model.apply(result.grad_W, result.grad_b)
        ledger.commit_batch(bid, decision.route, result.loss,
                             float(np.linalg.norm(result.grad_W)))
    return ledger
