"""Per-sample / per-batch ledger for the no-loss guarantee.

Every sample has a globally unique id ``bid * B + i``.  A batch is only
marked done *after* its gradient has been committed to the model; the commit
is idempotent per batch id.  Cancellation or read failure leaves the batch
in a re-runnable state, so a resumed executor processes it again and the
ledger's audit proves every sample was committed exactly once.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional


PENDING = "pending"
READING = "reading"
READ_OK = "read_ok"
COMPUTING = "computing"
COMMITTED = "committed"
INTERRUPTED = "interrupted"
FAILED = "failed"


@dataclass
class CommitRecord:
    bid: int
    route: str
    loss: float
    grad_norm: float
    step: int


class SampleLedger:
    def __init__(self, n_batches: int, B: int) -> None:
        self.n_batches = int(n_batches)
        self.B = int(B)
        self.n_samples = n_batches * B
        self._lock = threading.RLock()
        self.batch_state: Dict[int, str] = {b: PENDING for b in range(n_batches)}
        self.read_attempts: Dict[int, int] = {b: 0 for b in range(n_batches)}
        self.sample_commit_count = [0] * self.n_samples
        self.commits: List[CommitRecord] = []
        self._committed_batches = set()
        self.events: List[dict] = []

    # ---- state transitions -------------------------------------------------
    def _event(self, kind: str, bid: int, **extra) -> None:
        self.events.append({"kind": kind, "bid": bid, **extra})

    def begin_read_attempt(self, bid: int) -> int:
        with self._lock:
            self.read_attempts[bid] += 1
            self.batch_state[bid] = READING
            self._event("read_attempt", bid, attempt=self.read_attempts[bid])
            return self.read_attempts[bid]

    def record_read_failure(self, bid: int, attempt: int, error: str) -> None:
        with self._lock:
            self._event("read_failure", bid, attempt=attempt, error=error)

    def mark_read_ok(self, bid: int, read_s: float) -> None:
        with self._lock:
            self.batch_state[bid] = READ_OK
            self._event("read_ok", bid, attempts=self.read_attempts[bid], read_s=read_s)

    def mark_computing(self, bid: int) -> None:
        with self._lock:
            self.batch_state[bid] = COMPUTING

    def mark_interrupted(self, bid: int, reason: str) -> None:
        """Aborted before commit: samples go back to the pending pool."""
        with self._lock:
            self.batch_state[bid] = INTERRUPTED
            self._event("interrupted", bid, reason=reason,
                        attempts=self.read_attempts[bid])

    def mark_failed(self, bid: int, error: str) -> None:
        with self._lock:
            self.batch_state[bid] = FAILED
            self._event("batch_failed", bid, error=error)

    def commit_batch(self, bid: int, route: str, loss: float, grad_norm: float) -> bool:
        """Idempotent ordered commit. Returns True if this call committed."""
        with self._lock:
            if bid in self._committed_batches:
                self._event("commit_duplicate_skipped", bid)
                return False
            self._committed_batches.add(bid)
            self.batch_state[bid] = COMMITTED
            base = bid * self.B
            for i in range(self.B):
                sid = base + i
                self.sample_commit_count[sid] += 1
            self.commits.append(CommitRecord(
                bid=bid, route=route, loss=float(loss),
                grad_norm=float(grad_norm), step=len(self.commits),
            ))
            self._event("committed", bid, route=route, loss=float(loss))
            return True

    # ---- queries -----------------------------------------------------------
    def is_committed(self, bid: int) -> bool:
        with self._lock:
            return bid in self._committed_batches

    def pending_batches(self) -> List[int]:
        """Batches that still need a committed contribution (in id order)."""
        with self._lock:
            return [b for b in range(self.n_batches) if b not in self._committed_batches]

    @property
    def committed_batches(self) -> List[int]:
        with self._lock:
            return [c.bid for c in self.commits]

    @property
    def committed_sample_count(self) -> int:
        with self._lock:
            return sum(1 for c in self.sample_commit_count if c == 1)

    def read_failure_events(self) -> List[dict]:
        with self._lock:
            return [e for e in self.events if e["kind"] == "read_failure"]

    def audit(self) -> dict:
        """Exact-once accounting audit."""
        with self._lock:
            counts = self.sample_commit_count
            missing = [sid for sid, c in enumerate(counts) if c == 0]
            duplicated = [sid for sid, c in enumerate(counts) if c > 1]
            batch_missing = [
                b for b in range(self.n_batches) if b not in self._committed_batches
            ]
            return {
                "total_samples": self.n_samples,
                "committed_samples": sum(1 if c == 1 else 0 for c in counts),
                "missing_sample_ids": missing[:20],
                "missing_count": len(missing),
                "duplicated_sample_ids": duplicated[:20],
                "duplicated_count": len(duplicated),
                "committed_batches": sorted(self._committed_batches),
                "committed_batch_count": len(self._committed_batches),
                "missing_batches": batch_missing,
                "read_failure_count": len(self.read_failure_events()),
                "interrupted_batches": [
                    e["bid"] for e in self.events if e["kind"] == "interrupted"
                ],
                "ok": (
                    not missing and not duplicated
                    and len(self._committed_batches) == self.n_batches
                ),
            }
