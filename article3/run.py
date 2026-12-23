"""Article #3 orchestration using the Article #2 native vLLM launch scripts."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace

from .design import (STUDY, SEEDS, BASE_ALTERNATIVES, Screen, Cell, choose, expansion_decision,
                     formal_order, formal_plan, next_probe, tuning_rates)
from .evidence import package
from .measurement import native_dispatch, native_workload, queue_assessment, score
from .pressure import assessment
from .runtime import (ROOT, Interrupted, RunError, child_env, attention_evidence, process,
                      METRICS, prometheus_window, read_json, ready, run, samples, url, write_json)

SERVER = 8000
PROM = 19090
PYTHON = sys.executable
SERVE_SCRIPT = "vllm/scripts/01_serve_baseline.sh"
BENCH_SCRIPT = "vllm/scripts/02_bench_random_baseline.sh"


def qualifies(row):
    return (row["measurement_valid"] and row["queue"]["growth"] is False
            and row.get("dispatch", {}).get("passed", True) is True
            and row["metrics"]["joint_attainment"] >= STUDY["attainment"])


class Experiment:
    def __init__(self, args):
        self.args = args
        self.root = args.output.resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.cache = args.cache.resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.env = child_env(self.cache)
        self.env["PATH"] += ":" + str(self.cache / "tools")
        self.install_env = self.env | {"PROM_INSTALL_DIR": str(self.cache / "tools")}
        self.rows = []
        self.diagnostics = []
        self.configs = STUDY["configs"].copy()
        self.search = {"expansion": {}, "rate_probes": {}}
        self.prom_context = ExitStack()
        self.prom = None
        self.timing = {}

    @contextmanager
    def timed(self, phase):
        started = time.monotonic()
        print(f"Starting {phase}", flush=True)
        try:
            yield
        finally:
            self.timing[phase] = round(time.monotonic() - started, 3)
            write_json(self.root / "stage-timing.json", self.timing)
            print(f"Ended {phase} after {self.timing[phase]:.1f}s", flush=True)

    def setup(self):
        # Prove both directories are writable before model or server work.
        for directory in (self.root, self.cache):
            with tempfile.TemporaryFile(dir=directory) as test:
                test.write(b"article3")
                test.flush()
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        write_json(self.root / "session.json", {
            "experiment": self.root.name, "gpu": self.args.gpu, "commit": sha,
            "article2_source": STUDY["article2_source"], "hourly_rate": self.args.hourly_rate,
            "provider_image": STUDY["image_digest"], "stop_mode": "manual_console",
            "benchmark_client": "native_vllm_cli", "profile_requested": self.args.profile,
            "started_epoch": time.time(),
        })
        write_json(self.root / "study.json", STUDY)
        write_json(self.root / "scheduler-configs.json", self.configs)
        if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout:
            raise RunError("run from a clean committed checkout")
        run([PYTHON, "-m", "article3.runtime", "gpu", self.args.gpu, str(self.root / "gpu.json")],
            self.root / "gpu-preflight.log", self.env, 60)
        print(f"GPU and runtime verified: {read_json(self.root / 'gpu.json')}", flush=True)
        for command, filename in (
            (["df", "-h", str(self.root), str(self.cache)], "storage.txt"),
            (["nvidia-smi", "-q"], "nvidia-smi.txt"),
            (["lscpu"], "cpu.txt"), (["uname", "-srm"], "kernel.txt"),
        ):
            try:
                run(command, self.root / filename, self.env, 30)
            except (RunError, OSError) as error:
                print(f"Optional host metadata unavailable: {error}", flush=True)
        try:
            cpu = {"affinity": sorted(os.sched_getaffinity(0))}
            for file in ("cpu.max", "cpuset.cpus.effective", "memory.max"):
                path = Path("/sys/fs/cgroup") / file
                cpu[file] = path.read_text().strip() if path.is_file() else None
            write_json(self.root / "host-allocation.json", cpu)
        except (OSError, AttributeError) as error:
            print(f"Optional CPU allocation metadata unavailable: {error}", flush=True)
        print("Downloading or reusing pinned model", flush=True)
        run([PYTHON, "-m", "article3.runtime", "fetch", str(self.root)], None,
            self.env | {"HF_HUB_OFFLINE": "0"}, 900)
        self.snapshot = read_json(self.root / "snapshot.json")["path"]
        print(f"Model snapshot: {self.snapshot}", flush=True)
        print(f"Compilation cache: {self.env['VLLM_CACHE_ROOT']}", flush=True)

    def bench(self, point, count, rate, seed, *, profile=False):
        print(f"Native benchmark {point.name}: {count} requests at {rate} RPS, seed {seed}", flush=True)
        env = self.env | {
            "RUN_DIR": str(point), "RUN_ID": f"{self.root.name}_{point.parent.name}_{point.name}",
            "MODEL": STUDY["model"], "BENCH_TOKENIZER": self.snapshot, "PORT": str(SERVER),
            "NUM_PROMPTS": str(count), "NUM_WARMUPS": "0", "REQUEST_RATE": str(rate),
            "BURSTINESS": "1.0", "MAX_CONCURRENCY": "", "INPUT_LEN": str(STUDY["input_tokens"]),
            "OUTPUT_LEN": str(STUDY["output_tokens"]), "SEED": str(seed),
            "SLO_TTFT_MS": str(STUDY["ttft_ms"]), "SLO_TPOT_MS": str(STUDY["tpot_ms"]),
        }
        clock = {"perf_origin": time.perf_counter(), "wall_origin": time.time()}
        write_json(point / "native-workload.json", native_workload(count, rate, seed))
        command = ["bash", BENCH_SCRIPT]
        if profile:
            command.append("--profile")
        try:
            # The Article 2 wrapper already streams stdout and saves benchmark.log.
            run(command, None, env, count / rate + (240 if profile else 180))
        finally:
            clock["wrapper_end_epoch"] = time.time()
            write_json(point / "timing.json", clock)
        return read_json(point / "benchmark.json")

    def optional_metrics(self, directory, name):
        try:
            raw = url(SERVER, "/metrics", timeout=3).decode()
            (directory / name).write_text(raw)
        except (OSError, ValueError) as error:
            print(f"Optional metrics snapshot unavailable: {error}", flush=True)

    def start_prometheus(self):
        # The real smoke benchmark takes priority over monitoring setup.
        try:
            run(["bash", "runpod/bootstrap_article3.sh"], self.root / "bootstrap.log",
                self.install_env, 240)
            config = ROOT / "runpod/prometheus-article3.yml"
            run(["promtool", "check", "config", str(config)], self.root / "promtool.log",
                self.env, 25)
            command = ["prometheus", "--config.file=" + str(config),
                       "--storage.tsdb.path=" + str(self.cache / f"prom-{self.root.name}"),
                       f"--web.listen-address=127.0.0.1:{PROM}"]
            self.prom = self.prom_context.enter_context(
                process(command, self.root / "prometheus.log", self.env))
            ready(self.prom, PROM, "/-/ready", seconds=30)
        except (RunError, OSError, ValueError) as error:
            print(f"Prometheus unavailable; native benchmarks remain enabled: {error}", flush=True)
            self.diagnostics.append({"stage": "prometheus", "error": str(error)})
            self.prom_context.close()
            self.prom = None

    @contextmanager
    def server(self, name, config, warmup_seed=0, *, profile=False):
        directory = self.root / "launches" / name
        directory.mkdir(parents=True, exist_ok=False)
        tokens, seqs = self.configs[config]
        env = self.env | {
            "MODEL": self.snapshot, "RUN_DIR": str(directory), "RUN_ID": name,
            "PORT": str(SERVER), "HOST": "127.0.0.1", "GPU_UTIL": str(STUDY["gpu_memory_utilization"]),
            "MAX_MODEL_LEN": str(STUDY["max_model_len"]), "MAX_NUM_BATCHED_TOKENS": str(tokens),
            "MAX_NUM_SEQS": str(seqs), "PREFIX_CACHING": "off",
            "PREFIX_CACHE_OFF_FLAG": "--disable-prefix-caching",
            "PROFILER": "cuda" if profile else "none",
        }
        command = ["bash", SERVE_SCRIPT,
                   "--tokenizer", self.snapshot, "--served-model-name", STUDY["model"],
                   "--dtype", "bfloat16", "--kv-cache-dtype", "bfloat16", "--tensor-parallel-size", "1",
                   "--attention-backend", "FLASH_ATTN", "--enable-chunked-prefill", "--async-scheduling",
                   "--scheduling-policy", "fcfs", "--custom-histogram-buckets",
                   json.dumps({"iteration_tokens": [1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048,
                                                    4096, STUDY["expansion_token_bucket"], 8192, 16384]})]
        if profile:
            command = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                       "--trace-fork-before-exec=true", "--cuda-graph-trace=node",
                       "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                       "--output", str(directory / "profile"), *command]
        print(f"Launching {name}: {tokens} batched tokens / {seqs} sequences", flush=True)
        started = time.monotonic()
        # The proven server launcher tees engine output to server.log.
        with process(command, None, env) as proc:
            ready(proc, SERVER, "/health", seconds=420)
            ready_at = time.monotonic()
            warmup = directory / "warmup"
            warmup.mkdir()
            print(f"Running real 64-request smoke benchmark for {name}", flush=True)
            warm = self.bench(warmup, STUDY["warmup_requests"], STUDY["warmup_rate"], warmup_seed)
            metrics = score(warm, STUDY["warmup_requests"], self.args.hourly_rate)
            if (not metrics["evidence_valid"] or metrics["completed"] != STUDY["warmup_requests"]
                    or metrics["failed"] or metrics["undefined_tpot"]
                    or metrics["output_token_throughput"] <= 0 or not metrics["ttft_p95_ms"]
                    or not metrics["tpot_p95_ms"]):
                raise RunError(f"{name} smoke benchmark failed real inference validation")
            attention = attention_evidence((directory / "server.log").read_text(errors="replace"), self.args.gpu)
            # Explicit command and native engine evidence are sufficient. No server_info dependency.
            write_json(directory / "effective.json", {
                "configuration_source": "explicit_server_command", "attention": attention,
                "scheduler": {"max_num_batched_tokens": tokens, "max_num_seqs": seqs},
            })
            write_json(warmup / "smoke-result.json", metrics)
            print(f"SMOKE PASSED: {name}, {metrics['completed']} successful requests, "
                  f"{metrics['output_token_throughput']:.2f} output tok/s, "
                  f"native FA{attention['observed_flash_version']}", flush=True)
            write_json(directory / "launch-timing.json", {
                "startup_seconds": ready_at - started, "warmup_seconds": time.monotonic() - ready_at,
            })
            yield directory
            if profile:
                limit = time.monotonic() + 30
                report = directory / "profile.nsys-rep"
                while not report.is_file() and time.monotonic() < limit:
                    time.sleep(.5)

    def point(self, phase, cell, seed, launch, count, *, profile=False):
        directory = self.root / "points" / phase / f"{cell.label}-s{seed}"
        directory.mkdir(parents=True, exist_ok=False)
        metadata = dict(phase=phase, **asdict(cell), seed=seed, count=count,
                        launch=str(launch.relative_to(self.root)))
        write_json(directory / "point.json", metadata)
        row = metadata | {"measurement_valid": False, "metrics": {}, "queue": {"growth": None}}
        try:
            self.optional_metrics(directory, "metrics-before.prom")
            with ExitStack() as telemetry:
                try:
                    telemetry.enter_context(process(["bash", "vllm/scripts/04_collect_gpu_metrics.sh"],
                        directory / "gpu.log", self.env | {"RUN_DIR": str(directory), "SAMPLE_INTERVAL_S": "0.5"}))
                except (RunError, OSError) as error:
                    print(f"Optional GPU telemetry unavailable: {error}", flush=True)
                result = self.bench(directory, count, cell.rate, seed, profile=profile)

            # Score and preserve native detailed results independently of observability.
            row["metrics"] = score(result, count, self.args.hourly_rate)
            row["fingerprints"] = {"native_protocol_sha256": native_workload(count, cell.rate, seed)["native_protocol_sha256"]}
            row["measurement_valid"] = row["metrics"]["evidence_valid"]
            try:
                row["dispatch"] = native_dispatch(result, read_json(directory / "timing.json"), count, cell.rate)
            except (OSError, KeyError, ValueError, TypeError) as error:
                row["dispatch"] = {"passed": None, "reason": str(error)}
            row["measurement_valid"] &= row["dispatch"]["passed"] is not False
            self.optional_metrics(directory, "metrics-after.prom")
            if self.prom is not None and row["dispatch"].get("first_send_epoch") is not None:
                try:
                    first = row["dispatch"]["first_send_epoch"]
                    last = row["dispatch"]["last_send_epoch"]
                    end = row["dispatch"]["completion_epoch"]
                    telemetry = prometheus_window(PROM, first - 2, end, pressure=phase == "screen")
                    write_json(directory / "prometheus.json", telemetry)
                    queue = queue_assessment(samples(telemetry["vllm:num_requests_waiting"]), first, last,
                                             short=phase in ("screen", "profile"))
                    up = [(ts, value) for ts, value in samples(telemetry["up"]) if first <= ts <= end]
                    up_ok = bool(up) and len(up) >= max(1, int(.95 * (end - first)))
                    up_ok = (up_ok and all(value == 1 for _, value in up)
                             and up[0][0] - first <= 3 and end - up[-1][0] <= 3
                             and max((b[0] - a[0] for a, b in zip(up, up[1:])), default=0) <= 3)
                    row["scrapes_valid"] = up_ok
                    row["missing_metrics"] = [key for key in METRICS if not samples(telemetry.get(key, []))]
                    row["queue"] = queue if up_ok else {"growth": None, "observable": False}
                    if phase == "screen" and up_ok:
                        row["pressure"] = assessment(telemetry, first, last, self.configs[cell.config][1])
                except (RunError, OSError, KeyError, ValueError, TypeError) as error:
                    row["telemetry_error"] = str(error)
                    print(f"Optional Prometheus evidence incomplete: {error}", flush=True)
            if row["queue"]["growth"] is None:
                print(f"{cell.label}: queue evidence unavailable; raw measurements retained", flush=True)
        except (RunError, OSError, ValueError, KeyError, TypeError) as error:
            row["error"] = str(error)
            print(f"{phase} {cell.label} benchmark error: {error}", flush=True)
        finally:
            write_json(directory / "result.json", row)
            if row["measurement_valid"]:
                print(f"{phase} {cell.label} seed {seed}: joint attainment "
                      f"{row['metrics']['joint_attainment']:.2%}", flush=True)
            else:
                print(f"{phase} {cell.label} seed {seed}: invalid measurement", flush=True)
        return row

    def save_search(self):
        write_json(self.root / "screening.json", [
            asdict(row) | {"status": row.status} for row in self.rows
        ])
        write_json(self.root / "search-progress.json", self.search)

    def screen(self, config, rate, launch):
        print(f"screen {config} {rate} RPS", flush=True)
        cell = Cell(config, rate)
        row = self.point("screen", cell, STUDY["exploration_seed"], launch, cell.screen_prompts)
        metrics = row["metrics"]
        unqualified = cell.screen_prompts - metrics.get("joint_pass", 0)
        ttft_pressure = ((metrics.get("ttft_p95_ms") or 0) >= 400
                         or (unqualified > 0 and metrics.get("ttft_violations", 0) * 2 >= unqualified))
        self.rows.append(Screen(config, rate, metrics.get("joint_attainment", 0),
                                metrics.get("token_goodput", 0), row["measurement_valid"],
                                row["queue"]["growth"] if row.get("dispatch", {}).get("passed", True) else None,
                                row.get("fingerprints", {}),
                                row.get("pressure", {}), ttft_pressure,
                                dispatch_observed=row.get("dispatch", {}).get("passed", True) is True))
        current = self.rows[-1]
        matched = [item for item in self.rows if item.rate == rate and item.valid and item.fingerprints]
        if len({tuple(sorted(item.fingerprints.items())) for item in matched}) > 1:
            self.rows = [replace(item, valid=False) if item in matched else item for item in self.rows]
            self.search.setdefault("workload_mismatches", []).append(
                {"rate": rate, "configs": [item.config for item in matched]}
            )
        elif current.valid and not current.fingerprints:
            self.rows[-1] = replace(current, valid=False)
        self.save_search()

    def for_config(self, config):
        return [row for row in self.rows if row.config == config]

    def extra_probe(self, role, config, launch):
        rate = next_probe(self.for_config(config), extra=True)
        decision = {"config": config, "rate": rate}
        self.search["rate_probes"][role] = decision
        if rate is None:
            decision["status"] = "no_eligible_rate"
        else:
            decision["status"] = "attempted"
            if launch is None:
                with self.server(f"screen-extra-{role}-{config}", config) as fresh:
                    self.screen(config, rate, fresh)
            else:
                self.screen(config, rate, launch)
            decision["status"] = self.rows[-1].status
        self.save_search()

    def common_screening(self):
        with self.server("screen-C0", "C0") as launch:
            # C0's 64-request smoke benchmark has passed on this same server.
            self.start_prometheus()
            for index, rate in enumerate(STUDY["common_rates"]):
                self.screen("C0", rate, launch)
                if index == 0 and not self.rows[-1].valid:
                    raise RunError(f"initial C0 benchmark at {rate} RPS invalid")
            for _ in range(STUDY["screen_probes"]):
                rate = next_probe(self.for_config("C0"))
                if rate is None:
                    break
                self.screen("C0", rate, launch)
            self.extra_probe("controlled", "C0", launch)

    def screen_configuration(self, config, rates, servers):
        servers.close()
        try:
            launch = servers.enter_context(self.server(f"screen-{config}", config))
            for rate in rates:
                self.screen(config, rate, launch)
            return launch
        except (RunError, OSError, ValueError, KeyError) as error:
            self.diagnostics.append({"stage": f"screen-{config}", "error": str(error)})
            print(f"screen-{config} failed: {error}", flush=True)
            servers.close()
            return None

    def screening(self):
        try:
            self.common_screening()
        except (RunError, OSError, ValueError, KeyError) as error:
            self.diagnostics.append({"stage": "screen-C0", "error": str(error)})
            raise RunError(f"Initial C0 screening failed: {error}") from error
        rates = tuning_rates(self.for_config("C0"))
        if len(rates) < 2:
            rates = STUDY["common_rates"]
        order = BASE_ALTERNATIVES if self.args.gpu == "a100" else BASE_ALTERNATIVES[::-1]
        with ExitStack() as servers:
            active_name, active_launch = None, None
            for config in order:
                active_name = config
                active_launch = self.screen_configuration(config, rates, servers)

            for candidate in ("C3", "C4"):
                decision = expansion_decision(candidate, self.rows)
                self.search["expansion"][candidate] = decision
                if decision["status"] != "triggered":
                    continue
                rates = decision["rates"]
                if candidate == "C4":
                    self.configs[candidate] = [STUDY["expansion_batched_tokens"],
                                               self.configs[decision["parent"]][1]]
                    write_json(self.root / "scheduler-configs.json", self.configs)
                decision["config"] = self.configs[candidate]
                active_name = candidate
                active_launch = self.screen_configuration(candidate, rates, servers)
                candidate_rows = self.for_config(candidate)
                decision["measurements"] = {row.rate: row.status for row in candidate_rows}
                decision["status"] = ("tested" if len(candidate_rows) == len(rates)
                                      and all(row.status not in ("invalid_measurement", "unobservable") for row in candidate_rows)
                                      else "invalid_measurement")

            winner = choose(self.rows)
            if winner:
                launch = active_launch if winner.config == active_name else None
                if launch is None:
                    servers.close()
                try:
                    self.extra_probe("tuned", winner.config, launch)
                except (RunError, OSError, ValueError, KeyError) as error:
                    self.search["rate_probes"]["tuned"]["status"] = "invalid_measurement"
                    self.diagnostics.append({"stage": "tuned-rate-probe", "error": str(error)})
                    print(f"Tuned rate probe failed: {error}", flush=True)
        self.save_search()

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
                    print(f"{name} failed: {error}", flush=True)
                    write_json(self.root / f"{name}-error.json", self.diagnostics[-1])
        return results

    def maybe_fallback(self, plan, formal_rows):
        fallback = plan["fallback"]
        if fallback is None:
            return
        target = fallback["target"]
        rows = [row for row in formal_rows if all(row[key] == val for key, val in target.items())]
        # Fall back on a valid negative, never on an invalid or missing measurement alone.
        failed = any(row["measurement_valid"] and row.get("dispatch", {}).get("passed", True) is True
                     and (row["metrics"]["joint_attainment"] < STUDY["attainment"]
                          or row["queue"]["growth"] is True) for row in rows)
        if failed:
            self.formal({"cells": [fallback["cell"]]}, "fallback")

    def profile(self):
        try:
            run(["bash", "runpod/install_nsys_article2.sh"], self.root / "nsys-install.log", self.env, 240)
            run(["bash", "vllm/scripts/14_nsys_cuda_smoke.sh"], self.root / "nsys-smoke.log",
                self.env | {"OUT_DIR": str(self.cache / "article3-nsys-smoke")}, 120)
            with self.server("profile-C0", "C0", profile=True) as launch:
                self.point("profile", Cell("C0", 24), 0, launch, STUDY["profile_requests"], profile=True)
            if not (launch / "profile.nsys-rep").is_file():
                raise RunError("Nsight report missing")
        except (RunError, OSError) as error:
            self.diagnostics.append({"stage": "profile", "error": str(error)})
            print(f"Optional profiling failed: {error}", flush=True)

    def execute(self):
        with self.timed("setup"):
            self.setup()
        with self.prom_context:
            with self.timed("screening"):
                self.screening()
            plan = formal_plan(self.rows, self.search)
            plan["configs"] = self.configs
            write_json(self.root / "formal-plan.json", plan)
            with self.timed("formal"):
                results = self.formal(plan)
            with self.timed("fallback"):
                self.maybe_fallback(plan, results)
            if self.args.profile:
                with self.timed("profile"):
                    self.profile()


def main():
    parser = argparse.ArgumentParser(description="Run Article #3 using native vLLM launch scripts")
    parser.add_argument("--gpu", choices=STUDY["gpu"], required=True)
    parser.add_argument("--hourly-rate", type=float, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("/workspace/article3-cache"))
    parser.add_argument("--archives", type=Path, default=Path("/workspace/article3-archives"))
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.hourly_rate) or args.hourly_rate <= 0:
        parser.error("enter the actual positive hourly GPU rental rate")
    if args.output is None:
        name = f"article3-{args.gpu}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
        args.output = Path("/workspace/article3-evidence") / name

    def stop(_signal, _frame):
        raise Interrupted("operator requested recovery")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    session = Experiment(args)
    print(f"Evidence directory: {session.root}", flush=True)
    status, code = "finished", 0
    try:
        session.execute()
    except Interrupted as error:
        status, code = str(error), 2
    except (RunError, OSError, KeyError, ValueError, TypeError) as error:
        status, code = str(error), 1
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        print(f"Campaign outcome: {status}", flush=True)
        session.save_search()
        write_json(session.root / "outcome.json", {"status": status, "diagnostics": session.diagnostics})
        archive = package(session.root, args.archives)
        print(f"archive ready {archive}", flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
