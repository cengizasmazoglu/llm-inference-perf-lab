"""Exercise the actual Article #2 shell launchers without a GPU."""
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from article3 import analysis, run, runtime
from article3.design import Cell

FAKE_VLLM = r'''
import json
import os
from pathlib import Path
import sys
import time

args = sys.argv[1:]
def flag(name):
    return args[args.index(name) + 1]

if args[0] == "serve":
    assert flag("--max-num-batched-tokens") == "8192"
    assert flag("--max-num-seqs") == "96"
    assert flag("--attention-backend") == "FLASH_ATTN"
    print("Using FlashAttention version 2", flush=True)
    while True:
        time.sleep(1)
elif args[:2] == ["bench", "serve"]:
    n = int(flag("--num-prompts"))
    rate = float(flag("--request-rate"))
    assert flag("--num-warmups") == "0"
    assert flag("--backend") == "openai-chat"
    assert flag("--random-input-len") == "512"
    assert flag("--random-output-len") == "128"
    assert "--save-detailed" in args
    assert "--ignore-eos" in args
    start = time.perf_counter()
    failed = int(os.environ.get("FAIL_TEST_SMOKE", "0"))
    data = dict(num_prompts=n, duration=n/rate+1, completed=n-failed, failed=failed,
                ttfts=[.1]*n, latencies=[1.]*n, output_lens=[128]*(n-failed)+[0]*failed,
                input_lens=[541]*n, errors=[""]*(n-failed)+["failed"]*failed,
                start_times=[start+i/rate for i in range(n)], queue_times=[.001]*n)
    Path(flag("--result-dir"), flag("--result-filename")).write_text(json.dumps(data))
else:
    raise SystemExit(1)
'''


class NativeExecutionTests(unittest.TestCase):
    def experiment(self, root):
        exp = run.Experiment(SimpleNamespace(output=root / "article3-a100-test",
                              cache=root / "cache", gpu="a100", hourly_rate=2.19, profile=False))
        binary = root / "vllm"
        binary.write_text(f"#!{sys.executable}\n" + FAKE_VLLM)
        binary.chmod(0o755)
        exp.env["PATH"] = str(root) + ":" + exp.env["PATH"]
        exp.snapshot = str(root / "pinned-model")
        return exp

    def wait_for_log(self, exp, proc, *_args, **_kwargs):
        log = exp.root / "launches/screen-C0/server.log"
        end = time.monotonic() + 5
        while time.monotonic() < end:
            if log.is_file() and "Using FlashAttention version 2" in log.read_text():
                return
            if proc.poll() is not None:
                break
            time.sleep(.02)
        self.fail("fake engine did not start")

    def test_native_smoke_and_raw_evidence_survive_telemetry_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = self.experiment(Path(tmp))
            exp.prom = object()
            with patch.object(run, "ready", side_effect=lambda *a, **kw: self.wait_for_log(exp, *a, **kw)), \
                    patch.object(exp, "optional_metrics"), \
                    patch.object(run, "prometheus_window", side_effect=runtime.RunError("missing telemetry")):
                with exp.server("screen-C0", "C0") as launch:
                    smoke = runtime.read_json(launch / "warmup/smoke-result.json")
                    self.assertEqual(smoke["completed"], 64)
                    self.assertGreater(smoke["qualified_tokens"], 0)
                    self.assertIn("--num-prompts 64", (launch / "warmup/benchmark-command.txt").read_text())
                    self.assertIn("--request-rate 10", (launch / "warmup/benchmark-command.txt").read_text())
                    row = exp.point("screen", Cell("C0", 24), 0, launch, 512)
            self.assertTrue(row["measurement_valid"])
            self.assertIsNone(row["queue"]["growth"])
            self.assertFalse(run.qualifies(row))
            raw = exp.root / "points/screen/C0-r24-s0/benchmark.json"
            self.assertTrue(raw.is_file())
            session = {"gpu": "a100", "hourly_rate": 2.19, "benchmark_client": "native_vllm_cli"}
            recovered = list(analysis.point_rows(exp.root, session))[0]
            self.assertTrue(recovered["measurement_valid"])
            self.assertEqual(recovered["metrics"]["qualified_tokens"], row["metrics"]["qualified_tokens"])
            self.assertFalse(run.qualifies(recovered))

    def test_failed_smoke_aborts_before_any_campaign_or_prometheus(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp = self.experiment(Path(tmp))
            exp.env["FAIL_TEST_SMOKE"] = "1"
            with patch.object(run, "ready", side_effect=lambda *a, **kw: self.wait_for_log(exp, *a, **kw)), \
                    patch.object(exp, "start_prometheus") as monitoring, patch.object(exp, "point") as point:
                with self.assertRaisesRegex(runtime.RunError, "smoke benchmark failed"):
                    exp.screening()
            monitoring.assert_not_called()
            point.assert_not_called()
            self.assertEqual([p.name for p in (exp.root / "launches").iterdir()], ["screen-C0"])
            self.assertTrue((exp.root / "launches/screen-C0/warmup/benchmark.json").is_file())


if __name__ == "__main__":
    unittest.main()
