import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace

from .design import (STUDY, SEEDS, BASE_ALTERNATIVES, Screen, Cell, choose, expansion_decision,
                     formal_order, formal_plan, next_probe, tuning_rates)
from .evidence import package
from .measurement import dispatch, queue_assessment, score
from .pressure import assessment
from .runtime import (ROOT, Deadline, Cutoff, RunError, child_env, effective, process,
                      METRICS, prometheus_window, read_json, ready, run, samples, show_log_tail, url, write_json)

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
        self.configs = STUDY["configs"].copy()
        self.search = {"expansion": {}, "rate_probes": {}, "budget_limited": []}
        self.client = None
        self.client_launches = 0
        self.client_context = ExitStack()
        self.timing = {}

    @contextmanager
    def timed(self, phase):
        started = time.monotonic()
        print(f"Starting {phase}", flush=True)
        try:
            yield
        finally:
            print(f"Ended {phase} after {time.monotonic() - started:.1f}s", flush=True)
            self.timing[phase] = round(time.monotonic() - started, 3)
            write_json(self.root / "stage-timing.json", self.timing)

    def start_benchmark_client(self):
        self.client_context.close()
        self.client_launches += 1
        self.client = self.client_context.enter_context(process(
            [PYTHON, "-m", "article3.bench", "--worker"],
            self.root / f"benchmark-client-{self.client_launches}.log", self.env,
            stdin=subprocess.PIPE,
        ))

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
            "stop_mode": "manual_console" if args.manual else "provider_timer",
            "profile_requested": args.profile,
            "work_stop_epoch": args.work_stop, "rental_start_epoch": args.rental_start,
        })
        write_json(self.root / "study.json", STUDY)
        write_json(self.root / "scheduler-configs.json", self.configs)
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
        print(f"Model snapshot: {self.snapshot}", flush=True)
        print(f"Compilation cache: {self.env['VLLM_CACHE_ROOT']}", flush=True)
        self.start_benchmark_client()

    def bench(self, point, count, rate, seed, *, profile=False):
        self.deadline.require(count / rate + 25)
        print(f"Benchmark {point.name}: {count} requests at {rate} RPS, seed {seed}", flush=True)
        arguments = [
            "--backend", "openai-chat",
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
            arguments.append("--profile")
        write_json(point / "benchmark-command.json", ["vllm", "bench", "serve", *arguments])
        if self.client is None or self.client.poll() is not None:
            self.start_benchmark_client()
        started = time.monotonic()
        limit = count / rate + (120 if profile else 80)
        status = point / "client-status.json"
        try:
            payload = json.dumps({"directory": str(point), "args": arguments}) + "\n"
            self.client.stdin.write(payload.encode())
            self.client.stdin.flush()
            while not status.is_file():
                self.deadline.require()
                if self.client.poll() is not None:
                    raise RunError("benchmark worker exited")
                if time.monotonic() - started >= limit:
                    raise RunError("benchmark worker timed out")
                time.sleep(.05)
            if not read_json(status)["ok"]:
                raise RunError("benchmark worker failed; see the point log")
            return read_json(point / "benchmark.json")
        except (Cutoff, OSError, RunError, ValueError) as error:
            print(f"Benchmark {point.name} failed: {error}", flush=True)
            show_log_tail(point / "benchmark.log")
            # A timed-out event loop must never dispatch into a later point.
            self.client_context.close()
            self.client = None
            raise
        finally:
            write_json(point / "client-wall-time.json", {"seconds": time.monotonic() - started})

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
        tokens, seqs = self.configs[config]
        command = [
            "vllm", "serve", self.snapshot, "--tokenizer", self.snapshot,
            "--served-model-name", STUDY["model"], "--host", "127.0.0.1", "--port", str(SERVER),
            "--dtype", "bfloat16", "--kv-cache-dtype", "bfloat16", "--tensor-parallel-size", "1",
            "--attention-backend", "FLASH_ATTN", "--max-model-len", str(STUDY["max_model_len"]),
            "--gpu-memory-utilization", str(STUDY["gpu_memory_utilization"]),
            "--disable-prefix-caching", "--enable-chunked-prefill", "--async-scheduling",
            "--scheduling-policy", "fcfs", "--generation-config", "vllm",
            "--max-num-batched-tokens", str(tokens), "--max-num-seqs", str(seqs),
            "--custom-histogram-buckets", json.dumps({"iteration_tokens": [
                1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
                STUDY["expansion_token_bucket"], 8192, 16384,
            ]}),
        ]
        if profile:
            command = [
                "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                "--trace-fork-before-exec=true", "--cuda-graph-trace=node",
                "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                "--output", str(directory / "profile"), *command, "--profiler-config.profiler", "cuda",
            ]
        self.deadline.require(15)
        print(f"Launching {name}: {tokens} batched tokens / {seqs} sequences", flush=True)
        write_json(directory / "server-command.json", command)
        log = directory / "server.log"
        with process(command, log, self.env) as proc:
            started = time.monotonic()
            ready(proc, SERVER, "/health", self.deadline, seconds=150, log=log)
            config_record = effective(json.loads(url(SERVER, "/server_info?config_format=json")),
                                      log.read_text(errors="replace"), self.args.gpu, config, self.configs)
            write_json(directory / "effective.json", config_record)
            print(f"{name} backend verified: {config_record['attention']}", flush=True)
            ready_at = time.monotonic()
            warmup = directory / "warmup"
            warmup.mkdir()
            warm = self.bench(warmup, STUDY["warmup_requests"], STUDY["warmup_rate"], warmup_seed)
            if warm["completed"] != STUDY["warmup_requests"] or warm["failed"]:
                raise RunError("streaming warmup did not complete successfully")
            self.wait_empty()
            write_json(directory / "launch-timing.json", {
                "startup_seconds": ready_at - started,
                "warmup_seconds": time.monotonic() - ready_at,
            })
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
                telemetry = prometheus_window(PROM, first - 2, end, self.deadline,
                                              pressure=phase == "screen")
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
                                          if key in METRICS and not samples(value)]
                row["measurement_valid"] = (
                    row["dispatch"]["passed"] and row["metrics"]["evidence_valid"]
                    and row["queue"]["observable"] and up_ok and not row["missing_metrics"]
                )
                if phase == "screen":
                    try:
                        row["pressure"] = assessment(telemetry, first, last, self.configs[cell.config][1])
                    except (KeyError, ValueError, TypeError) as error:
                        row["pressure"] = {"reason": f"unobservable telemetry ({type(error).__name__})"}
        except (RunError, OSError, ValueError, KeyError) as error:
            row["error"] = str(error)
        finally:
            write_json(directory / "result.json", row)
            if not row["measurement_valid"]:
                print(f"{phase} {cell.label} seed {seed}: invalid measurement; "
                      f"{row.get('error') or 'check dispatch, queue and Prometheus evidence'}",
                      flush=True)
            else:
                print(f"{phase} {cell.label} seed {seed}: "
                      f"joint attainment {row['metrics']['joint_attainment']:.2%}", flush=True)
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
                                row["queue"]["growth"], row.get("fingerprints", {}),
                                row.get("pressure", {}), ttft_pressure))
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

    def search_fits(self, config, rates, *, launches=0, may_change_winner=False):
        plan = formal_plan(self.rows)
        reserve = estimate_formal(plan)
        fallback_reserve = estimate_formal({"cells": [plan["fallback"]["cell"]]}) if plan["fallback"] else 0
        if may_change_winner and config in ("C3", "C4"):
            fallback_reserve = max(fallback_reserve, estimate_formal({"cells": [asdict(Cell(config, min(rates)))]}))
        reserve += fallback_reserve
        if may_change_winner:
            # A newly selected configuration can add one formal launch per
            # seed when the current tuning selection shares the C0 server.
            current = plan["roles"].get("tuned")
            extra = estimate_formal({"cells": [asdict(Cell(config, min(rates)))]})
            if current and current["config"] != "C0":
                extra -= estimate_formal({"cells": [current]})
            reserve += max(0, extra)
        probes = sum(Cell(config, rate).screen_prompts / rate + 22 for rate in rates)
        return self.deadline.remaining() > reserve + 30 + launches * 100 + probes

    def budget_skip(self, config):
        if config not in self.search["budget_limited"]:
            self.search["budget_limited"].append(config)

    def extra_probe(self, role, config, launch):
        rate = next_probe(self.for_config(config), extra=True)
        decision = {"config": config, "rate": rate}
        self.search["rate_probes"][role] = decision
        if rate is None:
            decision["status"] = "no_eligible_rate"
        elif not self.search_fits(config, [rate], launches=int(launch is None),
                                  may_change_winner=role == "tuned"):
            decision["status"] = "budget_limited"
            self.budget_skip(config)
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
        anchors = STUDY["common_rates"]
        if not self.search_fits("C0", anchors, launches=1):
            self.budget_skip("C0")
            return
        with self.server("screen-C0", "C0") as launch:
            for rate in anchors:
                self.screen("C0", rate, launch)
                if self.rows[-1].status == "invalid_measurement":
                    raise RunError(f"initial C0 benchmark at {rate} RPS was invalid")
            for _ in range(STUDY["screen_probes"]):
                rate = next_probe(self.for_config("C0"))
                if rate is None:
                    break
                if not self.search_fits("C0", [rate]):
                    self.budget_skip("C0")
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
            for index, config in enumerate(order):
                remaining = len(order) - index
                if not self.search_fits(config, rates * remaining, launches=remaining,
                                        may_change_winner=True):
                    for skipped in order[index:]:
                        self.budget_skip(skipped)
                    break
                active_name = config
                active_launch = self.screen_configuration(config, rates, servers)

            for candidate in ("C3", "C4"):
                decision = expansion_decision(candidate, self.rows)
                self.search["expansion"][candidate] = decision
                if decision["status"] != "triggered":
                    continue
                rates = decision["rates"]
                if not self.search_fits(candidate, rates, launches=1, may_change_winner=True):
                    self.budget_skip(candidate)
                    decision["status"] = "budget_limited"
                    continue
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
                                      and all(row.status != "invalid_measurement" for row in candidate_rows)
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
        with self.timed("setup"):
            self.setup()
        prom_config = ROOT / "runpod/prometheus-article3.yml"
        run(["promtool", "check", "config", str(prom_config)], self.root / "promtool.log",
            self.env, self.deadline, 25)
        command = [
            "prometheus", "--config.file=" + str(prom_config),
            "--storage.tsdb.path=" + str(self.cache / f"prom-{self.root.name}"),
            f"--web.listen-address=127.0.0.1:{PROM}",
        ]
        with self.client_context, process(command, self.root / "prometheus.log", self.env) as prom:
            ready(prom, PROM, "/-/ready", self.deadline, seconds=30)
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
    parser = argparse.ArgumentParser(description="Run one authorized Article #3 Pod session")
    parser.add_argument("--gpu", choices=STUDY["gpu"], required=True)
    for path in ("output", "cache", "archives"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    for number in ("hourly-rate", "rental-start", "work-stop", "provider-stop"):
        parser.add_argument(f"--{number}", required=True, type=float)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--manual", action="store_true", help="provider-stop is a manual console stop target")
    parser.add_argument("--extra-probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not args.output.name.startswith(f"article3-{args.gpu}-")
            or not args.rental_start < args.work_stop < args.provider_stop
            or not math.isfinite(args.hourly_rate) or args.hourly_rate <= 0):
        parser.error("invalid authorized session parameters")
    # Signal the runner so it can seal the evidence before exiting.
    def stop(_signal, _frame):
        raise Cutoff("operator requested recovery")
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
        session.search["work_cutoff"] = True
        for candidate, decision in session.search["expansion"].items():
            if decision["status"] == "triggered":
                session.budget_skip(candidate)
                decision["status"] = "budget_limited"
    except (RunError, OSError, KeyError, ValueError) as error:
        status, code = str(error), 1
    finally:
        print(f"Campaign outcome: {status}", flush=True)
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        session.client_context.close()
        session.save_search()
        write_json(session.root / "outcome.json", {"status": status, "diagnostics": session.diagnostics})
        archive = package(session.root, args.archives)
        print(f"archive ready {archive}", flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
