"""Unit/integration tests for the sparse training executor.

Run with:  .venv/bin/python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sparse_exec.kernels import assert_paths_equivalent, run_path  # noqa: E402
from sparse_exec.ledger import SampleLedger  # noqa: E402
from sparse_exec.model import WeightedLogistic  # noqa: E402
from sparse_exec.router import DynamicRouter, FixedRouter  # noqa: E402
from sparse_exec.scenarios import (  # noqa: E402
    Scale, equivalence_sweep, run_resilience_scenario,
    run_policy_benchmark, sequential_path_parity,
)
from sparse_exec.sparse_data import BatchSource, build_schedule, FaultPlan  # noqa: E402


def tiny_scale(**over) -> Scale:
    kw = dict(name="verify", n_batches=8, B=64, D=2048, slots=2,
              read_workers=2, chunk_size=16, io_delay=(0.0, 0.0), seed=1320, K=8)
    kw.update(over)
    return Scale(**kw)


class TestKernelEquivalence(unittest.TestCase):
    def test_dense_and_sparse_gradients_match_across_mutation(self):
        report = equivalence_sweep(tiny_scale())
        self.assertEqual(report["cases"], 8)
        self.assertLess(report["worst_grad_rel"], 1e-9, report)
        self.assertLess(report["worst_loss_abs"], 1e-8, report)

    def test_zero_weights_are_identical(self):
        src = BatchSource(
            n_batches=2, B=16, D=64, K=3, seed=1,
            schedule=build_schedule(2, phase_lengths=[1, 1],
                                   densities=[(0.6, 0.0), (0.01, 0.0)]),
        )
        batch = src.make_batch(1)  # ultra sparse
        batch.w[:] = 0.0
        batch.w[3] = 1.0
        rng = np.random.default_rng(0)
        W = rng.normal(size=(64, 3))
        b = rng.normal(size=3)
        diff = assert_paths_equivalent(batch, W, b, rtol=1e-10, atol=1e-12)
        self.assertEqual(diff["weight_sum_abs"], 0.0)
        self.assertLess(diff["grad_W_max_rel"], 1e-9)

    def test_chunked_and_whole_agree(self):
        src = BatchSource(n_batches=1, B=40, D=128, K=4, seed=5)
        batch = src.make_batch(0)
        W = np.zeros((128, 4))
        b = np.zeros(4)
        whole = run_path("expand", batch, W, b, chunk_size=10_000)
        chunked = run_path("expand", batch, W, b, chunk_size=7)
        self.assertTrue(np.allclose(whole.grad_W, chunked.grad_W, rtol=1e-12, atol=1e-14))


class TestRouter(unittest.TestCase):
    def test_dynamic_routes_flip_at_sparsity_mutation(self):
        router = DynamicRouter.calibrate(B=64, D=2048, K=8, seed=11, repeats=3,
                                         chunk_size=16)
        rng = np.random.default_rng(12)
        from sparse_exec.router import _make_calib_batch
        sparse_batch = _make_calib_batch(0, 0.004, 64, 2048, rng, K=8)
        dense_batch = _make_calib_batch(1, 0.6, 64, 2048, rng, K=8)
        self.assertEqual(router.route(sparse_batch).route, "sparse")
        self.assertEqual(router.route(dense_batch).route, "expand")
        self.assertGreater(router.d_star, 0.005)
        self.assertLess(router.d_star, 0.1)

    def test_fixed_router_pins_path(self):
        r = FixedRouter("sparse")
        src = BatchSource(n_batches=1, B=8, D=32, seed=1)
        d = r.route(src.make_batch(0))
        self.assertEqual(d.route, "sparse")


class TestLedger(unittest.TestCase):
    def test_exactly_once_commit_and_idempotency(self):
        led = SampleLedger(n_batches=3, B=4)
        for b in range(3):
            self.assertTrue(led.commit_batch(b, "expand", 1.0, 0.1))
        self.assertFalse(led.commit_batch(0, "expand", 1.0, 0.1))  # duplicate
        audit = led.audit()
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["committed_samples"], 12)
        self.assertEqual(audit["duplicated_count"], 0)

    def test_pending_after_interruption(self):
        led = SampleLedger(4, 2)
        led.commit_batch(0, "expand", 0.1, 0.1)
        led.mark_interrupted(2, "cancel")
        self.assertEqual(led.pending_batches(), [1, 2, 3])


class TestResilienceScenario(unittest.TestCase):
    def test_cancel_readfail_resume_no_loss(self):
        scale = tiny_scale(n_batches=8, slots=2)
        with tempfile.TemporaryDirectory() as td:
            report = run_resilience_scenario(
                scale, cancel_target=4, cross_check=True, artifact_dir=td, verbose=False,
            )
        self.assertTrue(report["audit"]["ok"], report["audit"])
        self.assertEqual(report["audit"]["committed_samples"], scale.n_batches * scale.B)
        self.assertTrue(report["trigger_fired"])
        self.assertIn(4, report["run1"]["cancelled_bids"])
        self.assertEqual(set(report["routes_seen"]), {"expand", "sparse"})
        self.assertGreaterEqual(report["route_switches"], 1)
        self.assertLess(report["cross_check"]["max_grad_rel_err"], 1e-7)
        self.assertLess(report["sequential_parity"]["W_max_rel_diff"], 1e-8)

    def test_read_failures_actually_retry(self):
        plan = FaultPlan(failures={0: {1, 2}}, max_attempts=4, backoff_s=0.0)
        src = BatchSource(n_batches=2, B=8, D=32, seed=2)
        led = SampleLedger(2, 8)
        model = WeightedLogistic(32)
        from sparse_exec.executor import run_sequential
        run_sequential(src, model, FixedRouter("expand"), ledger=led,
                       chunk_size=4, fault_plan=plan)
        self.assertTrue(led.audit()["ok"])
        fails = led.read_failure_events()
        self.assertEqual(len(fails), 2)
        self.assertEqual(led.read_attempts[0], 3)  # fail attempt 1,2 then ok on 3


class TestBenchmarkSmoke(unittest.TestCase):
    def test_single_policy_writes_metrics(self):
        scale = Scale(name="quick", n_batches=8, B=64, D=2048, slots=2,
                      read_workers=2, chunk_size=16, io_delay=(0.0, 0.0), seed=7, K=8)
        with tempfile.TemporaryDirectory() as td:
            summary = run_policy_benchmark("dynamic", scale, artifact_dir=td)
            self.assertEqual(summary["policy"], "dynamic")
            self.assertEqual(summary["completed_batches"], 8)
            self.assertTrue(os.path.exists(summary["series_csv"]))
            self.assertTrue(os.path.exists(summary["timeline_csv"]))
            self.assertIn("expand", summary["routes"])
            self.assertIn("sparse", summary["routes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
