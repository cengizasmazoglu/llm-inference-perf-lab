import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict

from .design import (STUDY, SEEDS, CANDIDATES, Screen, Cell, choose,
                     formal_order, formal_plan, next_probe, tuning_rates)
from .evidence import package
from .measurement import dispatch, queue_assessment, score
from .runtime import (ROOT, Deadline, Cutoff, RunError, child_env, effective, process,
                      prometheus_window, read_json, ready, run, samples, url, write_json)

SERVER = 8000
PROM = 19090
PYTHON = sys.executable


def qualifies(row):
    return (row["measurement_valid"] and row["queue"]["growth"] is False
            and row["metrics"]["joint_attainment"] >= STUDY["attainment"])


def estimate_formal(plan):
    cells = [Cell(**raw) for raw in plan["cells"]]
    launches = len({cell.config for cell in cells}) * len(SEEDS)
    return launches * 92 + len(SEEDS) * sum(26 + cell.prompts / cell.rate for cell in cells)


class Experiment:
    def __init__(self, args):
        self.args = args
        self.root = args.output.resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        cache = args.cache.resolve()
        cache.mkdir(parents=True, exist_ok=True)
        self.deadline = Deadline(args.work_stop)
        self.env = child_env(cache)
        self.env["PATH"] += ":" + str(cache / "tools")
        self.install_env = self.env | {"PROM_INSTALL_DIR": str(cache / "tools")}
        self.cache = cache
        self.rows = []
        self.diagnostics = []

    def setup(self):
        self.deadline.require()
        args = self.args
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                      text=True, timeout=10).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True, timeout=10,
        )
        if status or sha != args.commit:
            raise RunError("checkout must be clean and match the requested experiment commit")
        write_json(self.root / "session.json", {
            "experiment": self.root.name, "gpu": args.gpu, "commit": sha,
            "article2_source": STUDY["article2_source"], "hourly_rate": args.hourly_rate,
            "provider_image": args.image, "provider_stop_epoch": args.provider_stop,
            "work_stop_epoch": args.work_stop, "rental_start_epoch": args.rental_start,
        })
        write_json(self.root / "study.json", STUDY)
        run(["bash", "runpod/bootstrap_article3.sh"], self.root / "bootstrap.log",
            self.install_env, self.deadline, 600)
        for cmd, filename in (
            ([PYTHON, "-m", "article3.runtime", "gpu", args.gpu, str(self.root / "gpu.json")],
             "gpu-preflight.log"),
            (["nvidia-smi", "-q"], "nvidia-smi.txt"), (["lscpu"], "cpu.txt"),
            (["uname", "-srm"], "kernel.txt"),
        ):
            run(cmd, self.root / filename, self.env, self.deadline, 45)
        cpu = {"affinity": sorted(os.sched_getaffinity(0))}
        for file in ("cpu.max", "cpuset.cpus.effective", "memory.max"):
            path = Path("/sys/fs/cgroup") / file
            cpu[file] = path.read_text().strip() if path.is_file() else None
        write_json(self.root / "host-allocation.json", cpu)
        run([PYTHON, "-m", "article3.runtime", "fetch", str(self.root)],
            self.root / "download.log", self.env | {"HF_HUB_OFFLINE": "0"}, self.deadline, 600)
        self.snapshot = read_json(self.root / "snapshot.json")["path"]

    def bench(self, point, count, rate, seed, *, profile=False):
        self.deadline.require(count / rate + 25)
        command = [
            PYTHON, "-m", "article3.bench", "bench", "serve", "--backend", "openai-chat",
            "--model", STUDY["model"], "--tokenizer", self.snapshot, "--host", "127.0.0.1",
            "--port", str(SERVER), "--endpoint", "/v1/chat/completions",
            "--dataset-name", "random", "--random-input-len", str(STUDY["input_tokens"]),
            "--random-output-len", str(STUDY["output_tokens"]), "--random-range-ratio", "0.0",
            "--num-prompts", str(count), "--num-warmups", "0", "--request-rate", str(rate),
            "--burstiness", "1.0", "--seed", str(seed), "--temperature", "0", "--ignore-eos",
            "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95,99",
            "--save-result", "--save-detailed", "--result-dir", str(point),
            "--result-filename", "benchmark.json", "--goodput", "ttft:500", "tpot:25",
            "--disable-tqdm",
        ]
        if profile:
            command.append("--profile")
        write_json(point / "benchmark-command.json", command)
        run(command, point / "benchmark.log",
            self.env | {"ARTICLE3_SCHEDULE_FILE": str(point / "schedule.json")},
            self.deadline, count / rate + (120 if profile else 80))
        return read_json(point / "benchmark.json")

    def wait_empty(self, seconds=8):
        limit = time.monotonic() + seconds
        while time.monotonic() < limit:
            self.deadline.require(2)
            metrics = url(SERVER, "/metrics").decode()
            gauges = {}
            for line in metrics.splitlines():
                if line.startswith(("vllm:num_requests_waiting{", "vllm:num_requests_running{",
                                    "vllm:num_requests_waiting ", "vllm:num_requests_running ")):
                    key = line.split("{", 1)[0].split()[0]
                    gauges[key] = gauges.get(key, 0.) + float(line.split()[-1])
            if len(gauges) == 2 and all(total == 0 for total in gauges.values()):
                return metrics
            time.sleep(.5)
        raise RunError("engine did not return to an observable empty state")

    @contextmanager
    def server(self, name, config, warmup_seed=0, *, profile=False):
        directory = self.root / "launches" / name
        directory.mkdir(parents=True, exist_ok=False)
        tokens, seqs = STUDY["configs"][config]
        command = [
            "vllm", "serve", self.snapshot, "--tokenizer", self.snapshot,
            "--served-model-name", STUDY["model"], "--host", "127.0.0.1", "--port", str(SERVER),
            "--dtype", "bfloat16", "--kv-cache-dtype", "bfloat16", "--tensor-parallel-size", "1",
            "--attention-backend", "FLASH_ATTN", "--max-model-len", str(STUDY["max_model_len"]),
            "--gpu-memory-utilization", str(STUDY["gpu_memory_utilization"]),
            "--disable-prefix-caching", "--enable-chunked-prefill", "--async-scheduling",
            "--scheduling-policy", "fcfs", "--generation-config", "vllm",
            "--max-num-batched-tokens", str(tokens), "--max-num-seqs", str(seqs),
        ]
        if profile:
            command = [
                "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                "--trace-fork-before-exec=true", "--cuda-graph-trace=node",
                "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                "--output", str(directory / "profile"), *command, "--profiler-config.profiler", "cuda",
            ]
        self.deadline.require(15)
        write_json(directory / "server-command.json", command)
        log = directory / "server.log"
        with process(command, log, self.env) as proc:
            ready(proc, SERVER, "/health", self.deadline, seconds=150)
            config_record = effective(json.loads(url(SERVER, "/server_info?config_format=json")),
                                      log.read_text(errors="replace"), self.args.gpu, config)
            write_json(directory / "effective.json", config_record)
            warmup = directory / "warmup"
            warmup.mkdir()
            warm = self.bench(warmup, STUDY["warmup_requests"], STUDY["warmup_rate"], warmup_seed)
            if warm["completed"] != STUDY["warmup_requests"] or warm["failed"]:
                raise RunError("streaming warmup did not complete successfully")
            self.wait_empty()
            yield directory
            if profile:
                report = directory / "profile.nsys-rep"
                wait_until = time.monotonic() + 30
                while not report.is_file() and time.monotonic() < wait_until:
                    self.deadline.require(10)
                    time.sleep(.5)

    def point(self, phase, cell, seed, launch, count, *, profile=False):
        directory = self.root / "points" / phase / f"{cell.label}-s{seed}"
        directory.mkdir(parents=True, exist_ok=False)
        metadata = dict(phase=phase, **asdict(cell), seed=seed, count=count,
                        launch=str(launch.relative_to(self.root)))
        write_json(directory / "point.json", metadata)
        row = metadata | {"measurement_valid": False, "metrics": {}, "queue": {"growth": None}}
        try:
            (directory / "metrics-before.prom").write_text(self.wait_empty())
            with process(["bash", "vllm/scripts/04_collect_gpu_metrics.sh"], directory / "gpu.log",
                         self.env | {"RUN_DIR": str(directory), "SAMPLE_INTERVAL_S": "0.5"}):
                result = self.bench(directory, count, cell.rate, seed, profile=profile)
            # A failed final provider request still contributes to the denominator.
            schedule = read_json(directory / "schedule.json")
            row["fingerprints"] = {key: schedule[key] for key in ("prompt_sha256", "arrival_sha256")}
            row["metrics"] = score(result, count, self.args.hourly_rate)
            row["dispatch"] = dispatch(result, schedule, count, cell.rate)
            (directory / "metrics-after.prom").write_bytes(url(SERVER, "/metrics"))
            if row["dispatch"].get("first_send_epoch") is not None:
                first = row["dispatch"]["first_send_epoch"]
                last = row["dispatch"]["last_send_epoch"]
                end = max(last, schedule["wall_origin"] + result["duration"])
                telemetry = prometheus_window(PROM, first - 2, end, self.deadline)
                write_json(directory / "prometheus.json", telemetry)
                row["queue"] = queue_assessment(
                    samples(telemetry["vllm:num_requests_waiting"]), first, last,
                    short=phase in ("screen", "profile"),
                )
                up = [(ts, value) for ts, value in samples(telemetry["up"]) if first <= ts <= end]
                up_ok = len(up) >= max(1, int(.95 * (end - first))) and bool(up)
                up_ok = up_ok and all(value == 1 for _, value in up)
                up_ok = (up_ok and up[0][0] - first <= 3 and end - up[-1][0] <= 3
                         and max((b[0] - a[0] for a, b in zip(up, up[1:])), default=0) <= 3)
                row["scrapes_valid"] = up_ok
                row["missing_metrics"] = [key for key, value in telemetry.items()
                                          if not samples(value)]
                row["measurement_valid"] = (
                    row["dispatch"]["passed"] and row["metrics"]["evidence_valid"]
                    and row["queue"]["observable"] and up_ok and not row["missing_metrics"]
                )
        except (RunError, OSError, ValueError, KeyError) as error:
            row["error"] = str(error)
        finally:
            write_json(directory / "result.json", row)
        return row

    def screen(self, config, rate, launch):
        print(f"screen {config} {rate} RPS", flush=True)
        row = self.point("screen", Cell(config, rate), STUDY["exploration_seed"],
                         launch, STUDY["screen_requests"])
        self.rows.append(Screen(config, rate, row["metrics"].get("joint_attainment", 0),
                                row["metrics"].get("token_goodput", 0), row["measurement_valid"],
                                row["queue"]["growth"]))

    def common_screening(self):
        with self.server("screen-C0", "C0") as launch:
            for rate in STUDY["common_rates"]:
                self.screen("C0", rate, launch)
            for _ in range(STUDY["screen_probes"]):
                rate = next_probe(self.rows)
                if rate is None or self.deadline.remaining() < 28 * 60:
                    break
                self.screen("C0", rate, launch)
    def screening(self):
        try:
            self.common_screening()
        except (RunError, OSError, ValueError, KeyError) as error:
            self.diagnostics.append({"stage": "screen-C0", "error": str(error)})
        if len(self.rows) < 2:
            return
        if self.deadline.remaining() < 34 * 60:
            self.diagnostics.append({"stage": "scheduler_search", "status": "skipped_to_preserve_formal"})
            return
        rates = tuning_rates(self.rows)
        other_configs = CANDIDATES[1:] if self.args.gpu == "a100" else CANDIDATES[:0:-1]
        for config in other_configs:
            try:
                with self.server(f"screen-{config}", config) as launch:
                    for rate in rates:
                        self.screen(config, rate, launch)
            except (RunError, OSError, ValueError, KeyError) as error:
                self.diagnostics.append({"stage": f"screen-{config}", "error": str(error)})
        # The optional extension uses the same deterministic opportunity per GPU.
        selected = choose(self.rows)
        if (selected and selected.config != "C0" and selected.rate == max(rates)
                and self.args.extra_probe):
            observed_config = [r for r in self.rows if r.config == selected.config]
            proposed = next_probe(observed_config)
            if proposed is not None and self.deadline.remaining() > estimate_formal(formal_plan(self.rows)) + 145:
                name = f"screen-extension-{selected.config}"
                try:
                    with self.server(name, selected.config) as launch:
                        self.screen(selected.config, proposed, launch)
                except (RunError, OSError) as error:
                    self.diagnostics.append({"stage": "optional_extension", "error": str(error)})

    def formal(self, plan, phase="formal"):
        results = []
        cells = [Cell(**raw) for raw in plan["cells"]]
        for index, seed in enumerate(SEEDS):
            for group in formal_order(cells, index):
                config = group[0].config
                name = f"{phase}-{config}-s{seed}"
                try:
                    with self.server(name, config, warmup_seed=seed) as launch:
                        for cell in group:
                            print(f"{phase} {cell.label} seed {seed}", flush=True)
                            results.append(self.point(phase, cell, seed, launch, cell.prompts))
                except (RunError, OSError, KeyError, ValueError) as error:
                    self.diagnostics.append({"launch": name, "error": str(error)})
                    write_json(self.root / f"{name}-error.json", self.diagnostics[-1])
        return results

    def maybe_fallback(self, plan, formal_rows):
        fallback = plan["fallback"]
        if fallback is None:
            return
        target = fallback["target"]
        rows = [row for row in formal_rows if all(row[key] == val for key, val in target.items())]
        # Fall back on a valid negative, never on an invalid or missing measurement alone.
        failed = any(row["measurement_valid"] and not qualifies(row) for row in rows)
        if failed and self.deadline.remaining() > estimate_formal({"cells": [fallback["cell"]]}) + 30:
            self.formal({"cells": [fallback["cell"]]}, "fallback")

    def profile(self):
        if not self.args.profile or self.deadline.remaining() < 420:
            self.diagnostics.append({"stage": "profile", "status": "skipped"})
            return
        try:
            run(["bash", "runpod/install_nsys_article2.sh"], self.root / "nsys-install.log",
                self.env, self.deadline, 120)
            run(["bash", "vllm/scripts/14_nsys_cuda_smoke.sh"], self.root / "nsys-smoke.log",
                self.env | {"OUT_DIR": str(self.cache / "article3-nsys-smoke")},
                self.deadline, 60)
            with self.server("profile-C0", "C0", profile=True) as launch:
                self.point("profile", Cell("C0", 24), 0, launch, STUDY["profile_requests"],
                           profile=True)
            report = launch / "profile.nsys-rep"
            if not report.is_file() or not report.stat().st_size:
                raise RunError("Nsight report missing")
            # 'nsys stats' may create a SQLite export next to its input.
            artifact = self.cache / "article3-diagnostic.nsys-rep"
            artifact.unlink(missing_ok=True)
            os.link(report, artifact)
            run(["nsys", "stats", "--report", "cuda_gpu_kern_sum", str(artifact)],
                launch / "kernel-summary.log", self.env, self.deadline, 60)
            summary = (launch / "kernel-summary.log").read_text()
            if "CUDA GPU Kernel Summary" not in summary or "does not contain CUDA kernel data" in summary:
                raise RunError("Nsight export contains no kernel summary")
            self.diagnostics.append({"stage": "profile", "status": "kernel_summary_verified"})
        except (RunError, OSError) as error:
            self.diagnostics.append({"stage": "profile", "error": str(error)})

    def execute(self):
        self.setup()
        prom_config = ROOT / "runpod/prometheus-article3.yml"
        run(["promtool", "check", "config", str(prom_config)], self.root / "promtool.log",
            self.env, self.deadline, 25)
        command = [
            "prometheus", "--config.file=" + str(prom_config),
            "--storage.tsdb.path=" + str(self.cache / f"prom-{self.root.name}"),
            f"--web.listen-address=127.0.0.1:{PROM}",
        ]
        with process(command, self.root / "prometheus.log", self.env) as prom:
            ready(prom, PROM, "/-/ready", self.deadline, seconds=30)
            self.screening()
            write_json(self.root / "screening.json", [asdict(row) for row in self.rows])
            plan = formal_plan(self.rows)
            write_json(self.root / "formal-plan.json", plan)
            results = self.formal(plan)
            self.maybe_fallback(plan, results)
            self.profile()


def main():
    parser = argparse.ArgumentParser(description="Run one authorized Article #3 Pod session")
    parser.add_argument("--gpu", choices=STUDY["gpu"], required=True)
    for path in ("output", "cache", "archives"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    for number in ("hourly-rate", "rental-start", "work-stop", "provider-stop"):
        parser.add_argument(f"--{number}", required=True, type=float)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--extra-probe", action="store_true")
    args = parser.parse_args()
    if (not args.output.name.startswith(f"article3-{args.gpu}-")
            or not args.rental_start < args.work_stop < args.provider_stop
            or not math.isfinite(args.hourly_rate) or args.hourly_rate <= 0):
        parser.error("invalid authorized session parameters")
    # The remote wrapper enters this process using exec, so SSH recovery can signal it.
    def stop(_signal, _frame):
        raise Cutoff("controller requested recovery")
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGHUP, stop)
    session = Experiment(args)
    status = "finished"
    code = 0
    try:
        session.execute()
    except Cutoff as error:
        status, code = str(error), 2
    except (RunError, OSError, KeyError, ValueError) as error:
        status, code = str(error), 1
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        write_json(session.root / "outcome.json", {"status": status, "diagnostics": session.diagnostics})
        archive = package(session.root, args.archives)
        print(f"archive ready {archive}", flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
