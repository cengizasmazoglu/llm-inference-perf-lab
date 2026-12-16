"""Record the workload from the pinned vLLM CLI without replacing its scheduler."""
from contextlib import redirect_stdout, redirect_stderr
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def digest(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def normalized_offsets(gamma, count, rate):
    # Match the scalar sampling, cumulative sum and normalization in v0.33.0.
    intervals = [gamma(shape=1.0, scale=1.0 / rate) for _ in range(count)]
    for i in range(1, count):
        intervals[i] += intervals[i - 1]
    factor = (count / rate) / intervals[-1]
    return [value * factor for value in intervals]


class WorkloadCapture:
    def __init__(self, original, rng, get_state):
        self.original = original
        self.rng = rng
        self.get_state = get_state
        self.calls = 0

    async def __call__(self, requests, rate, burstiness=1.0, ramp_up_strategy=None,
                       ramp_up_start_rps=None, ramp_up_end_rps=None, self_timed=False):
        if self.calls or burstiness != 1.0 or ramp_up_strategy is not None or self_timed:
            raise RuntimeError("unexpected vLLM arrival generator invocation")
        self.calls += 1
        self.requests = list(requests)
        self.rate = rate
        self.state = self.get_state()
        self.perf_origin = time.perf_counter()
        self.wall_origin = time.time()
        async for request in self.original(
            self.requests, rate, burstiness, ramp_up_strategy, ramp_up_start_rps,
            ramp_up_end_rps, self_timed,
        ):
            yield request

    def record(self):
        if self.calls != 1:
            raise RuntimeError("vLLM did not invoke the expected arrival generator")
        self.rng.set_state(self.state)
        offsets = normalized_offsets(self.rng.gamma, len(self.requests), self.rate)
        prompts = [[row.prompt, row.chat_messages, row.prompt_len, row.expected_output_len]
                   for row in self.requests]
        return {
            "prompt_sha256": digest(prompts), "arrival_sha256": digest(offsets),
            "planned_offsets_s": offsets, "perf_origin": self.perf_origin,
            "wall_origin": self.wall_origin,
        }


def capture_run(serve, invoke, path):
    import numpy as np
    from .runtime import write_json

    original = serve.get_request
    capture = WorkloadCapture(original, np.random.RandomState(), np.random.get_state)
    serve.get_request = capture
    try:
        invoke()
        write_json(path, capture.record())
    finally:
        serve.get_request = original


def serve_worker(requests, serve, parser):
    from .runtime import write_json

    for line in requests:
        operation = json.loads(line)
        folder = Path(operation["directory"])
        generation_started = time.monotonic()
        ok = False
        with (folder / "benchmark.log").open("x") as log, redirect_stdout(log), redirect_stderr(log):
            try:
                arguments = parser.parse_args(operation["args"])
                capture_run(serve, lambda: serve.main(arguments), folder / "schedule.json")
                ok = True
            except (Exception, SystemExit):
                traceback.print_exc(file=log)
            finally:
                # vLLM freezes GC for each run. Release those references before
                # the next fresh benchmark namespace and event loop.
                gc.unfreeze()
        write_json(folder / "client-status.json", {
            "ok": ok, "worker_wall_seconds": time.monotonic() - generation_started,
        })


def main():
    from vllm.benchmarks import serve

    if sys.argv[1:] == ["--worker"]:
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser = FlexibleArgumentParser()
        serve.add_cli_args(parser)
        serve_worker(sys.stdin, serve, parser)
    else:
        from vllm.entrypoints.cli.main import main as cli

        capture_run(serve, cli, Path(os.environ["ARTICLE3_SCHEDULE_FILE"]))


if __name__ == "__main__":
    main()
