from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from article3 import pressure, run, runtime
from article3.design import Cell, SEEDS, STUDY, Screen, bracket, expansion_decision, formal_plan, next_probe


def series(values, **labels):
    return [{"labels": labels, "values": [[ts, v] for ts, v in enumerate(values)]}]


def trace(*, near=1, alternating=False):
    limit = STUDY["expansion_token_bucket"]
    dates = range(25)
    return {
        pressure.RUNNING: series([128 if not alternating or t % 2 == 0 else 60 for t in dates]),
        pressure.WAITING: series([0 if alternating and t % 2 == 0 else 2 for t in dates], reason="capacity"),
        pressure.CACHE: series([.04] * 25),
        pressure.PREEMPTIONS: series([0] * 25),
        "up": series([1] * 25),
        pressure.ITERATIONS: series([20 * t for t in dates]),
        pressure.BUCKETS: [
            *series([(20 - near) * t for t in dates], le=f"{limit}.0"),
            *series([20 * t for t in dates], le="8192.0"),
        ],
    }


class PressureTests(unittest.TestCase):
    def test_sequence_and_waiting_must_align_in_same_scrape(self):
        result = pressure.assessment(trace(alternating=True), 1, 24, 128)
        self.assertGreaterEqual(result["samples"], 12)
        self.assertEqual(result["sequence_waiting_samples"], 0)
        self.assertFalse(result["sequence"])
        self.assertTrue(pressure.assessment(trace(), 1, 24, 128)["sequence"])

    def test_minimum_joint_sample_count_and_kv_pressure(self):
        data = trace()
        data[pressure.RUNNING][0]["values"] = data[pressure.RUNNING][0]["values"][:9]
        result = pressure.assessment(data, 1, 24, 128)
        self.assertIsNone(result["sequence"])
        self.assertEqual(result["reason"], "insufficient_aligned_scrapes")
        data = trace()
        data[pressure.CACHE] = series([.90] * 25)
        self.assertFalse(pressure.assessment(data, 1, 24, 128)["sequence"])

    def test_inclusive_integer_bucket_and_counter_reset(self):
        result = pressure.assessment(trace(), 1, 24, 128)
        self.assertTrue(result["token"])  # exactly 1 of 20 steps over le=7372
        self.assertEqual(result["queued_near_budget_count"] * 20, result["queued_iteration_count"])
        self.assertFalse(pressure.assessment(trace(near=0), 1, 24, 128)["token"])
        data = trace()
        data[pressure.ITERATIONS][0]["values"][14][1] = 0
        result = pressure.assessment(data, 1, 24, 128)
        self.assertIsNone(result["token"])
        self.assertEqual(result["reason"], "iteration_histogram_counter_reset")
        self.assertTrue(result["sequence"])

    def test_missing_bucket_and_missing_intervals_are_unobservable(self):
        data = trace()
        del data[pressure.BUCKETS][0]
        self.assertIsNone(pressure.assessment(data, 1, 24, 128)["token"])
        data = trace()
        data[pressure.BUCKETS][0]["values"].pop(15)
        self.assertIsNone(pressure.assessment(data, 1, 24, 128)["token"])
        data = trace()
        data[pressure.ITERATIONS] = series([100] * 25)
        data[pressure.BUCKETS][0] = series([99] * 25, le="7372")[0]
        self.assertIsNone(pressure.assessment(data, 1, 24, 128)["token"])


class ExpansionDesignTests(unittest.TestCase):
    def test_rate_counts_slots_and_boundaries(self):
        passing = [Screen("C0", rate, .99, rate) for rate in (24, 32, 48, 72, 108)]
        self.assertEqual(Cell("C0", 24).screen_prompts, 512)
        self.assertEqual(Cell("C0", 135).screen_prompts, 2700)
        self.assertEqual(Cell("C0", 135).prompts, 8100)
        self.assertEqual(next_probe(passing, extra=True), 135)
        self.assertIsNone(next_probe(passing + [Screen("C0", 135, .99, 135)], extra=True))
        invalid = Screen("C0", 144, 0, 0, valid=False)
        self.assertEqual(bracket(passing + [invalid])["status"], "open")
        self.assertEqual(bracket(passing + [invalid])["invalid_rates"], [144])
        failure = Screen("C0", 108, .70, 72)
        self.assertEqual(failure.status, "valid_slo_failure")
        bound = bracket(passing[:-1] + [failure], budget_limited=True)
        self.assertEqual(bound["status"], "resolved")
        self.assertTrue(bound["needs_refinement"])
        self.assertTrue(bound["budget_limited"])
        self.assertEqual(next_probe(passing[:-1] + [failure], extra=True), 90)
        self.assertIsNone(next_probe([passing[-2], Screen("C0", 77, .7, 10)], extra=True))

    def test_c3_behavior_requires_matched_rate_and_fingerprints(self):
        base = [Screen("C2", 48, .99, 4000, pressure={"sequence": False}),
                Screen("C2", 60, .99, 5000, fingerprints={"prompt": "same"},
                       pressure={"sequence": False})]
        c0 = Screen("C0", 60, .9, 4900, fingerprints={"prompt": "same"})
        self.assertEqual(expansion_decision("C3", base + [c0])["reason"], "matched_c2_improvement")
        mismatch = Screen("C0", 60, .9, 4900, fingerprints={"prompt": "different"})
        self.assertEqual(expansion_decision("C3", base + [mismatch])["status"], "screened_out")
        self.assertEqual(expansion_decision("C3", base[:1])["status"], "unobservable")

    def test_c4_parent_is_the_best_8192_candidate_and_requires_ttft_pressure(self):
        rows = [
            Screen("C1", 60, 1., 10000),
            Screen("C2", 48, .99, 4500, pressure={"token": False}),
            Screen("C2", 60, .99, 5500, pressure={"token": True}, ttft_pressure=True),
            Screen("C3", 48, .99, 4800, pressure={"token": True}),
            Screen("C3", 60, .99, 6000, pressure={"token": True}, ttft_pressure=True),
        ]
        decision = expansion_decision("C4", rows)
        self.assertEqual((decision["status"], decision["parent"]), ("triggered", "C3"))
        self.assertEqual(decision["rates"], [48, 60])
        self.assertEqual(expansion_decision("C4", rows[:-1])["parent"], "C2")


class ExpansionRunnerTests(unittest.TestCase):
    def rehearse(self, root, gpu):
        exp = run.Experiment(SimpleNamespace(
            gpu=gpu, output=root / f"article3-{gpu}-test", cache=root / gpu,
        ))
        starts = []
        measurements = []

        @contextmanager
        def server(name, config):
            starts.append((name, config))
            yield exp.root

        def point(phase, cell, seed, launch, count):
            self.assertEqual(seed, 0)
            self.assertEqual(count, cell.screen_prompts)
            measurements.append((phase, cell.config, cell.rate))
            rate_limits = {"C0": 77, "C1": 72, "C2": 91, "C3": 100, "C4": 112}
            qualifies = cell.rate <= rate_limits[cell.config]
            return {
                "measurement_valid": True, "queue": {"growth": False},
                "pressure": {"sequence": True, "token": True},
                "fingerprints": {"prompt": str(count), "arrival": str(cell.rate)},
                "metrics": {"joint_attainment": .99 if qualifies else .75,
                            "token_goodput": cell.rate * 120 * (1 + .06 * int(cell.config[1])),
                            "ttft_p95_ms": 450},
            }

        with patch.object(exp, "start_prometheus"), patch.object(exp, "server", side_effect=server), patch.object(exp, "point", side_effect=point):
            exp.screening()
        return exp, starts, measurements

    def test_same_opportunities_and_warm_winner_for_both_gpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a100, starts_a, points_a = self.rehearse(root, "a100")
            h100, starts_h, points_h = self.rehearse(root, "h100")
            self.assertEqual(sorted(points_a), sorted(points_h))
            self.assertEqual([cfg for _, cfg in starts_a], ["C0", "C1", "C2", "C3", "C4"])
            self.assertEqual([cfg for _, cfg in starts_h], ["C0", "C2", "C1", "C3", "C4"])
            for exp in (a100, h100):
                self.assertEqual(exp.configs["C4"], [16384, 256])
                self.assertEqual(exp.search["expansion"]["C3"]["status"], "tested")
                self.assertEqual(exp.search["expansion"]["C4"]["status"], "tested")
                self.assertEqual(exp.search["rate_probes"]["tuned"]["config"], "C4")
                plan = formal_plan(exp.rows, exp.search)
                self.assertTrue(plan["tuning_complete"])
                self.assertEqual(plan["roles"]["controlled"]["config"], "C0")
                self.assertEqual(plan["roles"]["tuned"]["config"], "C4")
                self.assertEqual(plan["seeds"], list(SEEDS))

    def test_initial_c0_failure_stops_before_alternatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = run.Experiment(SimpleNamespace(
                gpu="a100", output=root / "article3-a100-test",
                cache=root / "cache",
            ))
            with patch.object(exp, "server", side_effect=runtime.RunError("backend mismatch")) as server:
                with self.assertRaisesRegex(runtime.RunError, "Initial C0 screening failed"):
                    exp.screening()
                server.assert_called_once_with("screen-C0", "C0")

            @contextmanager
            def start(name, config):
                self.assertEqual(config, "C0")
                yield exp.root

            invalid = {"measurement_valid": False, "queue": {"growth": None},
                       "metrics": {}, "error": "benchmark worker failed"}
            with patch.object(exp, "start_prometheus"), patch.object(exp, "server", side_effect=start) as server, \
                    patch.object(exp, "point", return_value=invalid) as point:
                with self.assertRaisesRegex(runtime.RunError, "initial C0 benchmark at 24 RPS"):
                    exp.screening()
                server.assert_called_once_with("screen-C0", "C0")
                point.assert_called_once()

    def test_prometheus_selects_metrics_once_and_preserves_bucket_labels(self):
        payload = json.dumps({"status": "success", "data": {"result": [
            {"metric": {"__name__": pressure.BUCKETS, "le": "7372.0"}, "values": [[1, "3"], [3, "4"]]},
            {"metric": {"__name__": "up"}, "values": [[1, "1"], [2, "1"]]},
        ]}}).encode()
        with patch.object(runtime, "url", return_value=payload) as get:
            result = runtime.prometheus_window(19090, 1, 2, pressure=True)
        get.assert_called_once()
        self.assertEqual(result[pressure.BUCKETS][0]["labels"]["le"], "7372.0")
        self.assertEqual(result[pressure.BUCKETS][0]["values"], [[1, "3"]])


if __name__ == "__main__":
    unittest.main()
