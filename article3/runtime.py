import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import platform
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from .design import STUDY
from .pressure import PRESSURE_METRICS


ROOT = Path(__file__).resolve().parents[1]
LOCAL_HTTP = build_opener(ProxyHandler({}))
METRICS = (
    "up", "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total",
    *(f"vllm:request_{phase}_time_seconds_{stat}"
      for phase in ("queue", "prefill", "decode") for stat in ("sum", "count")),
)


class Cutoff(RuntimeError):
    pass


class RunError(RuntimeError):
    pass


def write_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    try:
        temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text())


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def child_env(workspace, offline=True):
    # Never inherit cloud, HF, SSH, proxy, or registry credentials.
    keys = ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_HOME",
            "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")
    safe = {key: os.environ[key] for key in keys if key in os.environ}
    home = workspace / "home"
    home.mkdir(exist_ok=True)
    safe.update({
        "HOME": str(home), "HF_HOME": str(workspace / "hf"),
        "VLLM_CACHE_ROOT": str(workspace / "vllm-cache"),
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_OFFLINE": str(int(offline)),
        "VLLM_SERVER_DEV_MODE": "1", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONUNBUFFERED": "1", "TZ": "UTC",
    })
    return safe


class Deadline:
    def __init__(self, stop_epoch):
        self.end = time.monotonic() + stop_epoch - time.time()

    def remaining(self):
        return max(0, self.end - time.monotonic())

    def require(self, seconds=0):
        if self.remaining() <= seconds:
            raise Cutoff("reserved recovery window reached")


@contextmanager
def process(command, log, env, cwd=ROOT, stdin=None):
    with log.open("xb") as output:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True, stdin=stdin)
        try:
            yield proc
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=4)
            # The leader can exit before engine/profiler children.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def show_log_tail(log):
    if log.is_file():
        print("\n".join(log.read_text(errors="replace").splitlines()[-20:]), flush=True)


def run(command, log, env, deadline, timeout):
    deadline.require()
    print(f"Starting {log.name}", flush=True)
    try:
        with process(command, log, env) as proc:
            remaining = deadline.remaining()
            try:
                code = proc.wait(timeout=min(timeout, remaining))
            except subprocess.TimeoutExpired as error:
                if remaining <= timeout:
                    raise Cutoff("deadline while running subprocess") from error
                raise RunError(f"timed out: {Path(command[0]).name}") from error
            if code:
                raise RunError(f"exit {code}: {Path(command[0]).name}")
    except (RunError, Cutoff, OSError):
        show_log_tail(log)
        raise
    print(f"Finished {log.name}", flush=True)


def url(port, path, timeout=2, body=None):
    req = Request(f"http://127.0.0.1:{port}{path}", data=body)
    with LOCAL_HTTP.open(req, timeout=timeout) as response:
        return response.read()


def ready(proc, port, path, deadline, seconds=120, log=None):
    stop = time.monotonic() + seconds
    with (log.open(errors="replace") if log is not None else nullcontext()) as output:
        try:
            while time.monotonic() < stop:
                if output is not None:
                    print(output.read(), end="", flush=True)
                deadline.require(2)
                if proc.poll() is not None:
                    raise RunError(f"service exited during readiness ({proc.returncode})")
                try:
                    url(port, path)
                    return
                except (OSError, URLError):
                    time.sleep(.5)
            raise RunError("service readiness timed out")
        finally:
            if output is not None:
                print(output.read(), end="", flush=True)


def validate_gpu(gpu, fields, torch_device):
    expected = STUDY["gpu"][gpu]
    name, memory, driver, mig, capability = fields
    total_mib = int(memory)
    cc = tuple(map(int, capability.split(".")))
    if (name != expected["name"] or cc != tuple(expected["cc"]) or mig != "Disabled"
            or not (79_000 <= total_mib <= 82_000)):
        raise RunError("GPU SKU, memory, compute capability or disabled MIG check failed")
    if int(driver.split(".")[0]) < STUDY["min_cuda_driver_major"]:
        raise RunError("host NVIDIA driver is too old for CUDA 13")
    if (torch_device["count"] != 1 or tuple(torch_device["cc"]) != cc
            or not torch_device["bf16"] or abs(torch_device["mib"] - total_mib) > 2048):
        raise RunError("PyTorch CUDA visibility, memory or BF16 check failed")
    return {"name": name, "memory_mib": total_mib, "driver": driver, "mig": mig, "cc": cc}


def gpu_record(gpu):
    import torch
    import vllm

    query = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version,mig.mode.current,compute_cap",
        "--format=csv,noheader,nounits",
    ], text=True, timeout=15)
    lines = query.strip().splitlines()
    if len(lines) != 1 or not torch.cuda.is_available() or torch.version.cuda != "13.0":
        raise RunError("expected one visible CUDA 13.0 device")
    props = torch.cuda.get_device_properties(0)
    metadata = validate_gpu(gpu, [field.strip() for field in lines[0].split(",")], {
        "count": torch.cuda.device_count(), "cc": (props.major, props.minor),
        "bf16": torch.cuda.is_bf16_supported(), "mib": props.total_memory / 2**20,
    })
    if vllm.__version__ != STUDY["vllm"] or torch.__version__ != STUDY["torch"]:
        raise RunError("vLLM/PyTorch image version mismatch")
    torch.ones(8, device="cuda", dtype=torch.bfloat16).sum().item()
    packages = {name: version(name) for name in (
        "vllm", "torch", "transformers", "tokenizers", "numpy", "aiohttp", "triton",
    )}
    from vllm.benchmarks import serve
    if platform.machine() != "x86_64":
        raise RunError("expected an x86_64 serving image")
    return metadata | {"packages": packages, "python": sys.version.split()[0],
                       "cuda": torch.version.cuda, "bench_source_sha256": file_digest(Path(serve.__file__))}


def effective(data, log, gpu, config, configs=None):
    full = data["vllm_config"]
    scheduler = full["scheduler_config"]
    cache = full["cache_config"]
    attention = full["attention_config"]
    compilation = full["compilation_config"]
    model = full["model_config"]
    parallel = full["parallel_config"]
    tokens, seqs = (STUDY["configs"] if configs is None else configs)[config]
    rate_checks = {
        "max_num_batched_tokens": tokens, "max_num_seqs": seqs, "enable_chunked_prefill": True,
        "async_scheduling": True, "policy": "fcfs",
    }
    for key, value in rate_checks.items():
        if scheduler.get(key) != value:
            raise RunError(f"effective scheduler mismatch: {key}")
    for key in ("max_num_scheduled_tokens", "max_num_active_seqs"):
        if scheduler.get(key) not in (None, tokens if key == "max_num_scheduled_tokens" else seqs):
            raise RunError(f"unexpected scheduler ceiling: {key}")
    if (cache.get("enable_prefix_caching") is not False
            or cache.get("cache_dtype") != "bfloat16"
            or cache.get("gpu_memory_utilization") != STUDY["gpu_memory_utilization"]
            or model.get("max_model_len") != STUDY["max_model_len"]
            or str(model.get("dtype")).removeprefix("torch.") != "bfloat16"
            or model.get("quantization") is not None
            or parallel.get("tensor_parallel_size") != 1):
        raise RunError("effective cache, model or tensor-parallel configuration mismatch")
    # vLLM's backend enum value is a class path in JSON serialization.
    # The native version log comes from the actual FlashAttention backend.
    versions = set(re.findall(r"Using FlashAttention version (\d+)", log))
    target = STUDY["gpu"][gpu]["flash_version"]
    configured_backend = attention.get("backend")
    flash_aliases = {
        "FLASH_ATTN", "FlashAttentionBackend", "FlashAttention",
        "AttentionBackendEnum.FLASH_ATTN",
        "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend",
    }
    unspecified = {None, "", "auto", "AUTO", "None", "null"}
    configured_values = ([configured_backend.get(key) for key in ("name", "value")]
                         if isinstance(configured_backend, dict) else [configured_backend])
    configured_ok = all(value is None or (isinstance(value, str)
                        and value in flash_aliases | unspecified) for value in configured_values)
    # Explicit selection is logged as "Using AttentionBackendEnum.X backend."
    # Automatic selection is logged as "Using X attention backend out of ...".
    selected = set(re.findall(r"\bUsing ([\w.]+) attention backend\b", log))
    selected.update(re.findall(r"\bUsing (AttentionBackendEnum\.\w+) backend\.", log))
    selected.update(re.findall(
        r"\bUsing ((?:FLASH|TRITON|TORCH|ROCM|FLEX|XFORMERS)[A-Z0-9_]+) backend\.", log
    ))
    requested_version = attention.get("flash_attn_version")
    if (versions != {str(target)} or selected - flash_aliases
            or not configured_ok
            or requested_version not in (None, target, str(target))):
        raise RunError(
            f"FLASH_ATTN verification failed: configured={configured_backend!r}, "
            f"selected={sorted(selected)}, requested_version={requested_version!r}, "
            f"observed_versions={sorted(versions)}, expected_version={target}"
        )
    if not compilation.get("cudagraph_mode"):
        raise RunError("CUDA graph mode missing from effective config")
    return {
        "scheduler": {key: scheduler.get(key) for key in (
            *rate_checks, "max_num_scheduled_tokens", "max_num_active_seqs",
            "long_prefill_token_threshold", "prefill_schedule_interval", "stream_interval",
            "max_num_partial_prefills", "max_long_partial_prefills",
        )},
        "cache": {key: cache.get(key) for key in (
            "enable_prefix_caching", "cache_dtype", "gpu_memory_utilization", "block_size",
            "num_gpu_blocks", "kv_cache_memory_bytes",
        )},
        "model": {"dtype": "bfloat16", "max_model_len": model["max_model_len"],
                  "quantization": model.get("quantization"), "tensor_parallel_size": 1},
        "attention": {"backend": "FLASH_ATTN", "configured_backend": configured_backend,
                      "observed_backends": sorted(selected), "observed_flash_version": target,
                      "requested_flash_version": requested_version},
        "compilation": {key: compilation.get(key) for key in (
            "mode", "backend", "cudagraph_mode", "cudagraph_capture_sizes",
            "max_cudagraph_capture_size", "cudagraph_num_of_warmups",
        )},
    }


def prometheus_window(port, start, end, deadline, *, pressure=False):
    metrics = METRICS + PRESSURE_METRICS if pressure else METRICS
    deadline.require(2)
    duration = max(1, int(end - start) + 2)
    names = "|".join(metrics)
    expression = f'{{job="vllm",__name__=~"{names}"}}[{duration}s]'
    query = urlencode({"query": expression, "time": end})
    response = json.loads(url(port, f"/api/v1/query?{query}", timeout=2))
    if response["status"] != "success":
        raise RunError("Prometheus range query failed")
    result = {metric: [] for metric in metrics}
    for row in response["data"]["result"]:
        labels = row["metric"]
        result[labels["__name__"]].append({
            "labels": labels,
            "values": [[ts, value] for ts, value in row["values"] if start <= ts <= end],
        })
    return result


def samples(series):
    # Sum across local engine labels at corresponding scrape times.
    values = {}
    for row in series:
        for ts, value in row["values"]:
            values[ts] = values.get(ts, 0.0) + float(value)
    return sorted(values.items())


def fetch_model(root):
    from huggingface_hub import snapshot_download

    revision = STUDY["revision"]
    def download(local_only):
        return Path(snapshot_download(
            repo_id=STUDY["model"], revision=revision, token=False, local_files_only=local_only,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
        ))

    def complete(snapshot):
        if (snapshot.name != revision or not (snapshot / "config.json").is_file()
                or not all((snapshot / file).is_file() for file in ("tokenizer.json", "tokenizer_config.json"))):
            return False
        index = snapshot / "model.safetensors.index.json"
        if not index.is_file():
            return (snapshot / "model.safetensors").is_file()
        shards = set(read_json(index)["weight_map"].values())
        return bool(shards) and all((snapshot / name).is_file() for name in shards)

    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot = download(local_only=True)
        reused = complete(snapshot)
    except LocalEntryNotFoundError:
        reused = False
    if not reused:
        snapshot = download(local_only=False)
    if not complete(snapshot):
        raise RunError("missing pinned model/tokenizer files")
    print("Used complete local model snapshot" if reused else "Verified downloaded model snapshot")
    inventory = {str(path.relative_to(snapshot)): file_digest(path)
                 for path in sorted(snapshot.rglob("*")) if path.is_file()}
    write_json(root / "snapshot.json", {"path": str(snapshot), "model": STUDY["model"],
                                        "revision": revision, "sha256": inventory})


if __name__ == "__main__":
    action, arg, *rest = sys.argv[1:]
    if action == "fetch":
        fetch_model(Path(arg))
    elif action == "gpu":
        write_json(Path(rest[0]), gpu_record(arg))
    else:
        raise SystemExit("unknown runtime action")
