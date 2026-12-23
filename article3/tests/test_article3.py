from contextlib import contextmanager
import os
from pathlib import Path
import signal
import sqlite3
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


from article3 import analysis, evidence, measurement, run, runtime, trace
from article3.design import Cell, SEEDS, Screen, STUDY, bracket, choose, formal_order, formal_plan
from article3.design import next_probe, tuning_rates


def benchmark(n=4, duration=2.0):
    return {
        "num_prompts": n, "duration": duration, "completed": n, "failed": 0,
        "output_lens": [128] * n, "input_lens": [541] * n, "errors": [""] * n,
        "ttfts": [.10] * n, "latencies": [1.0] * n, "request_goodput": n / duration,
    }


class DesignTests(unittest.TestCase):
    def test_raises_lowers_bisects_and_stops(self):
        def p(rate, attainment=1):
            return Screen("C0", rate, attainment, rate * 128)
        self.assertEqual(next_probe([p(24), p(32)]), 48)
        self.assertEqual(next_probe([p(24, .9), p(32, .1)]), 16)
        self.assertEqual(next_probe([p(24), p(32, .3)]), 28)
        self.assertIsNone(next_probe([p(24), p(26, .7)]))
        self.assertEqual(tuning_rates([p(24), p(32, .3)]), [24, 32])
        self.assertEqual(bracket([p(24, .1), p(32)])["nonmonotone"], True)
        self.assertEqual(bracket([p(24), p(32)])["fail"], None)

    def test_selection_margin_ties_and_invalidity(self):
        points = [
            Screen("C0", 28, .979, 4000), Screen("C1", 27, .99, 3500),
            Screen("C2", 32, 1., 5000, backlog_growth=True),
            Screen("C0", 32, 1., 5000, valid=False),
            Screen("C2", 27, .99, 3500),
        ]
        self.assertEqual(choose(points).config, "C1")
        self.assertIsNone(choose(points[2:4]))

    def test_formal_dedup_and_one_frozen_lower_fallback(self):
        a = [Screen("C0", 24, 1., 2500), Screen("C0", 28, .99, 2750),
             Screen("C1", 18, .99, 2100), Screen("C1", 26, .99, 2900)]
        plan = formal_plan(a)
        self.assertEqual(plan["seeds"], [101, 202, 303])
        self.assertNotIn(STUDY["exploration_seed"], SEEDS)
        self.assertEqual(len(plan["cells"]), 3)
        self.assertEqual(plan["fallback"]["cell"], {"config": "C1", "rate": 18})
        self.assertEqual(len(formal_plan(a[:1])["cells"]), 1)
        no_match = formal_plan([Screen("C0", 24, .1, 0)])
        self.assertEqual(no_match["roles"], {"common": {"config": "C0", "rate": 24}})
        self.assertEqual(Cell("C0", 24).prompts, 2048)
        self.assertEqual(Cell("C0", 54).prompts, 3240)
        cells = [Cell(**item) for item in plan["cells"]]
        self.assertEqual(formal_order(cells, 1)[0][0].config, "C1")
        self.assertEqual([cell.rate for cell in formal_order(cells, 0)[0]], [24, 28])
        self.assertEqual([cell.rate for cell in formal_order(cells, 1)[1]], [28, 24])


class MeasurementTests(unittest.TestCase):
    def test_joint_threshold_uses_actual_tokens_and_final_duration(self):
        data = benchmark(4, 4.)
        data.update(output_lens=[2, 5, 12, 0], ttfts=[.5, .1, .501, 0],
                    latencies=[.525, .21, .56, 0],
                    errors=["", "", "", "timeout"], completed=3, failed=1)
        row = measurement.score(data, 4, 3.60)
        self.assertTrue(row["evidence_valid"])
        self.assertEqual(row["joint_pass"], 1)
        self.assertEqual(row["qualified_tokens"], 2)
        self.assertEqual(row["joint_attainment"], .25)
        self.assertEqual(row["token_goodput"], .5)
        self.assertAlmostEqual(row["cost_per_million"], 2000)
        self.assertEqual(row["output_token_throughput"], 19/4)

    def test_missing_and_undefined_tpot(self):
        data = benchmark(3)
        data["output_lens"] = [128, 1]
        row = measurement.score(data, 3, 2.19)
        self.assertEqual(row["missing"], 1)
        self.assertEqual(row["joint_attainment"], 1/3)
        self.assertEqual(row["undefined_tpot"], 1)
        self.assertFalse(row["evidence_valid"])

    def test_an_entirely_failed_run_is_a_valid_negative(self):
        data = benchmark(2)
        data.update(completed=0, failed=2, errors=["500", "timeout"], output_lens=[0, 0])
        row = measurement.score(data, 2, 4.39)
        self.assertTrue(row["evidence_valid"])
        self.assertEqual(row["token_goodput"], 0)
        self.assertIsNone(row["cost_per_million"])

    def test_dispatch_gate_and_schedule_mismatch(self):
        schedule = {"planned_offsets_s": [.5, 1., 1.5, 2.],
                    "perf_origin": 100., "wall_origin": 1700000000.}
        data = {"start_times": [100.501, 101.001, 101.501, 102.001], "queue_times": [.001] * 4}
        self.assertTrue(measurement.dispatch(data, schedule, 4, 2)["passed"])
        data["start_times"][2] += .120
        self.assertFalse(measurement.dispatch(data, schedule, 4, 2)["passed"])
        data["start_times"].pop()
        self.assertFalse(measurement.dispatch(data, schedule, 4, 2)["passed"])

    def test_native_dispatch_missing_optional_queue_and_rate_mismatch(self):
        data = benchmark(4)
        data["start_times"] = [100., 100.5, 101., 101.5]
        timing = {"perf_origin": 100., "wall_origin": 1700000000.}
        self.assertIsNone(measurement.native_dispatch(data, timing, 4, 2)["passed"])
        data["queue_times"] = [.001] * 4
        self.assertTrue(measurement.native_dispatch(data, timing, 4, 2)["passed"])
        data["start_times"][-1] = 102.
        self.assertFalse(measurement.native_dispatch(data, timing, 4, 2)["passed"])

    def test_queue_growth_is_valid_negative_and_sparse_is_unknown(self):
        steady = [(float(t), 1.) for t in range(80)]
        rising = [(float(t), float(t // 4)) for t in range(80)]
        self.assertFalse(measurement.queue_assessment(steady, 0, 75)["growth"])
        self.assertTrue(measurement.queue_assessment(rising, 0, 75)["growth"])
        self.assertIsNone(measurement.queue_assessment(steady[::4], 0, 75)["growth"])
        self.assertTrue(measurement.queue_assessment(steady, 0.2, 4.9, short=True)["observable"])
        row = {"measurement_valid": True, "queue": {"growth": True},
               "metrics": {"joint_attainment": .99}}
        self.assertFalse(run.qualifies(row))
        self.assertTrue(row["measurement_valid"])


class RuntimeTests(unittest.TestCase):
    def test_gpu_info_assertions_and_native_effective_config(self):
        for gpu, flash in (("a100", 2), ("h100", 3)):
            spec = STUDY["gpu"][gpu]
            cc = spec["cc"]
            card = [spec["name"], "81920", "595.112.07", "Disabled", ".".join(map(str, cc))]
            props = {"count": 1, "cc": cc, "bf16": True, "mib": 81920}
            self.assertEqual(runtime.validate_gpu(gpu, card, props)["name"], spec["name"])
            card[3] = "Enabled"
            with self.assertRaises(runtime.RunError):
                runtime.validate_gpu(gpu, card, props)
            engine_log = f"Using AttentionBackendEnum.FLASH_ATTN backend.\nUsing FlashAttention version {flash}"
            self.assertEqual(runtime.attention_evidence(engine_log, gpu)["observed_flash_version"], flash)
            self.assertEqual(runtime.attention_evidence(f"Using FlashAttention version {flash}", gpu)["backend"], "FLASH_ATTN")
            for conflicting in (
                engine_log + "\nUsing AttentionBackendEnum.FLASHINFER backend.",
                engine_log + "\nUsing TRITON_ATTN attention backend out of potential backends.",
                engine_log + "\nUsing FlashAttention version 9",
                "Using AttentionBackendEnum.FLASH_ATTN backend.",
            ):
                with self.assertRaisesRegex(runtime.RunError, "FLASH_ATTN verification failed"):
                    runtime.attention_evidence(conflicting, gpu)

    def test_a100_visible_memory_tolerance(self):
        card = [STUDY["gpu"]["a100"]["name"], "81920", "595.112.07", "Disabled", "8.0"]
        props = {"count": 1, "cc": (8, 0), "bf16": True, "mib": 81920 - 767}
        self.assertEqual(runtime.validate_gpu("a100", card, props)["memory_mib"], 81920)
        self.assertEqual(runtime.validate_gpu("a100", card, props | {"mib": 81920 - 2048})["memory_mib"], 81920)
        with self.assertRaisesRegex(runtime.RunError, "PyTorch CUDA visibility"):
            runtime.validate_gpu("a100", card, props | {"mib": 81920 - 2049})

    def test_failed_launch_and_readiness_timeout(self):
        proc = Mock()
        proc.poll.return_value = 3
        with self.assertRaisesRegex(runtime.RunError, "exited"):
            runtime.ready(proc, 1234, "/health")
        proc.poll.return_value = None
        with self.assertRaisesRegex(runtime.RunError, "timed out"):
            runtime.ready(proc, 1234, "/health", seconds=0)

    def test_subprocess_timeout_and_cleanup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(runtime.RunError, "timed out"):
                runtime.run([sys.executable, "-c", "import time; time.sleep(30)"],
                            root / "timeout.log", os.environ.copy(),
                            .05)
            with runtime.process([sys.executable, "-c", "import time; time.sleep(30)"],
                                 root / "cleanup.log", os.environ.copy()) as child:
                pid = child.pid
            self.assertEqual(child.returncode, -signal.SIGTERM)
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_environment_has_no_credentials(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "RUNPOD_API_KEY": "private", "HF_TOKEN": "private", "AWS_SECRET_ACCESS_KEY": "private",
            "PIP_INDEX_URL": "https://user:password@example.invalid", "SSH_AUTH_SOCK": "/run/local",
        }):
            safe = runtime.child_env(Path(directory))
            for key in ("RUNPOD_API_KEY", "HF_TOKEN", "AWS_SECRET_ACCESS_KEY", "PIP_INDEX_URL",
                        "SSH_AUTH_SOCK"):
                self.assertNotIn(key, safe)


class RunnerTests(unittest.TestCase):
    def test_formal_continues_after_failed_launch_and_retains_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = run.Experiment(SimpleNamespace(output=root / "article3-a100-test",
                                 cache=root / "cache", ))
            calls = []

            @contextmanager
            def server(name, config, warmup_seed):
                if warmup_seed == 101:
                    raise runtime.RunError("injected first launch failure")
                yield exp.root

            def point(phase, cell, seed, launch, count):
                calls.append((phase, cell.label, seed, count))
                return {"seed": seed}

            with patch.object(exp, "server", side_effect=server), patch.object(exp, "point", side_effect=point):
                exp.formal({"cells": [{"config": "C0", "rate": 24}]})
            self.assertEqual([call[2] for call in calls], [202, 303])
            self.assertTrue((exp.root / "formal-C0-s101-error.json").is_file())

    def test_fallback_only_runs_after_valid_negative(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = run.Experiment(SimpleNamespace(output=root / "article3-a100-test",
                                 cache=root / "cache", ))
            plan = {"fallback": {"target": {"config": "C0", "rate": 32},
                                 "cell": {"config": "C0", "rate": 24}}}
            bad = {"config": "C0", "rate": 32, "measurement_valid": False,
                   "queue": {"growth": True}, "metrics": {"joint_attainment": .5}}
            with patch.object(exp, "formal") as formal:
                exp.maybe_fallback(plan, [bad])
                formal.assert_not_called()
                exp.maybe_fallback(plan, [bad | {"measurement_valid": True}])
                formal.assert_called_once_with({"cells": [plan["fallback"]["cell"]]}, "fallback")


class ArtifactTests(unittest.TestCase):
    def test_pack_extract_checksum_and_credential_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "article3-a100-fixture"
            run_dir.mkdir()
            (run_dir / "point.json").write_text("{}\n")
            archive = evidence.package(run_dir, root / "out")
            evidence.verify(archive)
            unpacked = evidence.extract(archive, root / "received")
            self.assertEqual((unpacked / "point.json").read_text(), "{}\n")
            with self.assertRaises(FileExistsError):
                evidence.extract(archive, root / "received")
            with archive.open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                evidence.verify(archive)
            (run_dir / "point.json").write_text('{"RUNPOD_API_KEY":"mock_private_12345"}')
            with self.assertRaisesRegex(ValueError, "withheld"):
                evidence.package(run_dir, root / "blocked")
            self.assertFalse(list((root / "blocked").glob("*.tar.gz")))
            (run_dir / "point.json").unlink()
            (run_dir / "symlink.txt").symlink_to("/etc/passwd")
            with self.assertRaisesRegex(ValueError, "unsupported"):
                evidence.package(run_dir, root / "blocked")

    def test_trace_reports_union_and_separates_native_families(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "trace.sqlite"
            with sqlite3.connect(database) as db:
                db.executescript("""
                    CREATE TABLE StringIds(id INT, value TEXT);
                    INSERT INTO StringIds VALUES(1, 'flash::flash_fwd_kernel'), (2, 'hopper_gemm');
                    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INT, end INT, demangledName INT);
                    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0, 10, 1), (5, 14, 2), (16, 20, 1);
                """)
            report = trace.summarize(database, 3)
            self.assertEqual(report["kernel_union_ns"], 18)
            self.assertEqual(report["kernel_families"]["flash_attention"]["count"], 2)


def sample_session(root, gpu, rate, *, fails=False):
    root.mkdir()
    commit = "a" * 40
    hourly = STUDY["gpu"][gpu]["reference_rate"]
    runtime.write_json(root / "session.json", {
        "gpu": gpu, "hourly_rate": hourly, "provider_image": STUDY["image"], "commit": commit,
    })
    runtime.write_json(root / "snapshot.json", {"model": STUDY["model"], "revision": STUDY["revision"],
                                               "sha256": {"config.json": "test"}})
    runtime.write_json(root / "gpu.json", {
        "python": "3.12.3", "cuda": "13.0", "packages": {"vllm": "0.33.0"},
        "bench_source_sha256": "same",
    })
    screen = [Screen("C0", 24, 1., 3000)]
    if rate != 24:
        screen.append(Screen("C0", rate, 1., rate * 128))
    plan = formal_plan(screen)
    runtime.write_json(root / "formal-plan.json", plan)
    for item in plan["cells"]:
        cell = Cell(**item)
        count = cell.prompts
        for seed in SEEDS:
            directory = root / "points" / "formal" / f"{cell.label}-s{seed}"
            directory.mkdir(parents=True)
            launch = root / "launches" / f"{cell.config}-s{seed}"
            launch.mkdir(parents=True, exist_ok=True)
            (launch / "effective.json").write_text("{}")
            runtime.write_json(directory / "point.json", {
                "phase": "formal", "config": cell.config, "rate": cell.rate, "seed": seed,
                "count": count, "launch": str(launch.relative_to(root)),
            })
            n = count / cell.rate
            offsets = [(i + 1) / cell.rate for i in range(count)]
            data = benchmark(count, n + 2)
            if fails and seed == 202:
                data["ttfts"] = [.8] * count
            data.update(start_times=[100.001 + offset for offset in offsets], queue_times=[.001] * count)
            runtime.write_json(directory / "benchmark.json", data)
            runtime.write_json(directory / "schedule.json", {
                "arrival_sha256": f"matched-rate-{cell.rate}-seed-{seed}", "prompt_sha256": str(seed),
                "planned_offsets_s": offsets, "perf_origin": 100., "wall_origin": 1000.,
            })
            runtime.write_json(directory / "prometheus.json", {
                key: [{"values": [[ts, 1.] for ts in range(999, 1003 + int(n))]}]
                for key in runtime.METRICS
            })
            runtime.write_json(directory / "result.json", {"scrapes_valid": True, "missing_metrics": []})


class AnalysisTests(unittest.TestCase):
    def test_tuned_comparison_requires_both_valid_searches(self):
        points = [
            {"gpu": gpu, "config": "C1", "status": "confirmed", "rate": rate,
             "pooled_token_goodput": rate * 128, "hourly_rate": STUDY["gpu"][gpu]["reference_rate"]}
            for gpu, rate in (("a100", 24), ("h100", 52))
        ]
        plan = {"roles": {"tuned": {"config": "C1", "rate": 24}}, "tuning_complete": True}
        open_plan = plan | {"tuning_complete": False}
        balanced = analysis.comparison(points, {"a100": plan, "h100": plan}, True)
        self.assertEqual(balanced["B_selected_tuning"]["status"], "h100_lower_cost")
        incomplete = analysis.comparison(points, {"a100": plan, "h100": open_plan}, True)
        self.assertEqual(incomplete["B_selected_tuning"]["status"], "unresolved")

    def test_analysis_exports_measured_economics_and_renders_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_session(root / "a100", "a100", 24)
            sample_session(root / "h100", "h100", 54)
            out = root / "figures"
            result = analysis.analyze([root / "a100", root / "h100"], out,
                                      [{"estimated_compute_usd": 7.68}])
            self.assertTrue(result["platform_stack_matches"])
            self.assertEqual(result["comparison"]["A_common"]["status"], "a100_lower_cost")
            self.assertEqual(result["comparison"]["A_highest_confirmed"]["status"], "h100_lower_cost")
            self.assertAlmostEqual(result["campaign_estimated_compute_usd"], 7.68)
            self.assertTrue((out / "article3-slo-economics.png").stat().st_size > 1000)
            self.assertTrue((out / "article3-slo-economics.svg").stat().st_size > 1000)

    def test_negative_run_and_cross_gpu_schedule_mismatch_cannot_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_session(root / "a100", "a100", 24)
            sample_session(root / "h100", "h100", 24, fails=True)
            out = root / "result"
            result = analysis.analyze([root / "a100", root / "h100"], out, make_figures=False)
            h100 = next(row for row in result["formal_cells"] if row["gpu"] == "h100")
            self.assertEqual(h100["status"], "valid_negative")
            self.assertEqual(h100["valid_repetitions"], 3)
            self.assertIsNone(h100["pooled_cost_per_million"])
            self.assertEqual(result["comparison"]["A_common"]["status"], "unresolved")
            schedule = root / "h100/points/formal/C0-r24-s101/schedule.json"
            runtime.write_json(schedule, runtime.read_json(schedule) | {"arrival_sha256": "mismatch"})
            result = analysis.analyze([root / "a100", root / "h100"], root / "second", make_figures=False)
            self.assertEqual(len(result["workload_conflicts"]), 1)
            self.assertFalse(any(row["status"] == "confirmed" for row in result["formal_cells"]))


if __name__ == "__main__":
    unittest.main()
