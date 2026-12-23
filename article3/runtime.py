import hashlib
from importlib.metadata import PackageNotFoundError, version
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


class Interrupted(RuntimeError):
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
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONUNBUFFERED": "1", "TZ": "UTC",
    })
    return safe


@contextmanager
def process(command, log, env, cwd=ROOT, stdin=None):
    with (log.open("xb") if log is not None else nullcontext()) as output:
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
    if log is not None and log.is_file():
        print("\n".join(log.read_text(errors="replace").splitlines()[-20:]), flush=True)


def run(command, log, env, timeout):
    print(f"Starting {log.name if log else Path(command[0]).name}", flush=True)
    try:
        with process(command, log, env) as proc:
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired as error:
                raise RunError(f"timed out: {Path(command[0]).name}") from error
            if code:
                raise RunError(f"exit {code}: {Path(command[0]).name}")
    except (RunError, OSError):
        show_log_tail(log)
        raise
    print(f"Finished {log.name if log else Path(command[0]).name}", flush=True)


def url(port, path, timeout=2, body=None):
    req = Request(f"http://127.0.0.1:{port}{path}", data=body)
    with LOCAL_HTTP.open(req, timeout=timeout) as response:
        return response.read()


def ready(proc, port, path, seconds=120):
    stop = time.monotonic() + seconds
    while time.monotonic() < stop:
        if proc.poll() is not None:
            raise RunError(f"service exited during readiness ({proc.returncode})")
        try:
            url(port, path)
            return
        except (OSError, URLError):
            time.sleep(.5)
    raise RunError("service readiness timed out")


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
    packages = {}
    for name in ("vllm", "torch", "transformers", "tokenizers", "numpy", "aiohttp", "triton"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    if platform.machine() != "x86_64":
        raise RunError("expected an x86_64 serving image")
    source = Path(vllm.__file__).parent / "benchmarks" / "serve.py"
    try:
        source_digest = file_digest(source) if source.is_file() else None
    except OSError:
        source_digest = None
    return metadata | {"packages": packages, "python": sys.version.split()[0],
                       "cuda": torch.version.cuda, "bench_source_sha256": source_digest}


def attention_evidence(log, gpu):
    """Verify the attention backend using the engine's actual runtime logs."""
    versions = set(re.findall(r"Using FlashAttention version (\d+)", log))
    target = STUDY["gpu"][gpu]["flash_version"]
    flash_aliases = {
        "FLASH_ATTN", "FlashAttentionBackend", "FlashAttention",
        "AttentionBackendEnum.FLASH_ATTN",
        "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend",
    }
    selected = set(re.findall(r"\bUsing ([\w.]+) attention backend\b", log))
    selected.update(re.findall(r"\bUsing (AttentionBackendEnum\.\w+) backend\.", log))
    selected.update(re.findall(
        r"\bUsing ((?:FLASH|TRITON|TORCH|ROCM|FLEX|XFORMERS)[A-Z0-9_]+) backend\.", log
    ))
    if versions != {str(target)} or selected - flash_aliases:
        raise RunError(
            f"FLASH_ATTN verification failed: selected={sorted(selected)}, "
            f"observed_versions={sorted(versions)}, expected_version={target}"
        )
    return {"backend": "FLASH_ATTN", "observed_backends": sorted(selected),
            "observed_flash_version": target}


def prometheus_window(port, start, end, *, pressure=False):
    metrics = METRICS + PRESSURE_METRICS if pressure else METRICS
    duration = max(1, int(end - start) + 2)
    names = "|".join(metrics)
    expression = f'{{job="vllm",__name__=~"{names}"}}[{duration}s]'
    query = urlencode({"query": expression, "time": end})
    response = json.loads(url(port, f"/api/v1/query?{query}", timeout=5))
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
