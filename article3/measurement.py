import hashlib
import json
import math
from collections import Counter
from statistics import median

from .design import STUDY


def percentile(values, fraction):
    if not values:
        return None
    data = sorted(values)
    index = (len(data) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return data[lower] + (data[upper] - data[lower]) * (index - lower)


def cost(hourly, token_goodput):
    return hourly * 1_000_000 / (3600 * token_goodput) if token_goodput > 0 else None


def score(result, expected, hourly):
    """Score detailed vLLM results independently, including incomplete evidence."""
    duration = result["duration"]
    if not math.isfinite(duration) or duration <= 0 or expected < 1:
        raise ValueError("invalid benchmark duration or request count")
    keys = ("ttfts", "latencies", "output_lens", "input_lens", "errors")
    arrays = [result[key] for key in keys]
    records = min(map(len, arrays))
    if max(map(len, arrays)) > expected:
        raise ValueError("benchmark contains more records than the plan")
    counts = Counter()
    inputs, outputs, ttfts, tpots = [], [], [], []
    completed_tokens = qualified_tokens = 0
    for ttft, latency, output, input_len, error in zip(*arrays):
        if error:
            counts["failed"] += 1
            continue
        counts["completed"] += 1
        if any(type(length) is not int or length < 0 for length in (input_len, output)):
            counts["bad_lengths"] += 1
            continue
        inputs.append(input_len)
        outputs.append(output)
        completed_tokens += output
        if (not all(math.isfinite(value) for value in (ttft, latency))
                or ttft < 0 or latency < ttft):
            counts["bad_timing"] += 1
            continue
        ttft_ms = ttft * 1000
        ttfts.append(ttft_ms)
        ttft_ok = ttft_ms <= STUDY["ttft_ms"] + 1e-9
        counts["ttft_pass"] += ttft_ok
        counts["ttft_violations"] += not ttft_ok
        if output < 2:
            counts["undefined_tpot"] += 1
            continue
        tpot_ms = (latency - ttft) * 1000 / (output - 1)
        tpots.append(tpot_ms)
        tpot_ok = tpot_ms <= STUDY["tpot_ms"] + 1e-9
        counts["tpot_pass"] += tpot_ok
        if ttft_ok and tpot_ok:
            counts["joint_pass"] += 1
            qualified_tokens += output
    missing = expected - records
    valid = (not missing and not counts["bad_timing"] and not counts["bad_lengths"]
             and result.get("num_prompts") == expected
             and counts["completed"] == result.get("completed")
             and counts["failed"] == result.get("failed"))
    token_goodput = qualified_tokens / duration
    return {
        "submitted_denominator": expected, "recorded": records, "missing": missing,
        "completed": counts["completed"], "failed": counts["failed"],
        "undefined_tpot": counts["undefined_tpot"], "duration_s": duration,
        "evidence_valid": valid, "ttft_pass": counts["ttft_pass"], "tpot_pass": counts["tpot_pass"],
        "ttft_violations": counts["ttft_violations"],
        "ttft_attainment": counts["ttft_pass"] / expected,
        "tpot_attainment": counts["tpot_pass"] / expected,
        "joint_pass": counts["joint_pass"], "joint_attainment": counts["joint_pass"] / expected,
        "request_goodput": counts["joint_pass"] / duration, "qualified_tokens": qualified_tokens,
        "token_goodput": token_goodput, "request_throughput": counts["completed"] / duration,
        "output_token_throughput": completed_tokens / duration,
        "total_token_throughput": (sum(inputs) + completed_tokens) / duration,
        "cost_per_million": cost(hourly, token_goodput),
        "ttft_p95_ms": percentile(ttfts, 0.95), "tpot_p95_ms": percentile(tpots, 0.95),
        "input_distribution": dict(sorted(Counter(inputs).items())),
        "output_distribution": dict(sorted(Counter(outputs).items())),
        "vllm_goodput": result.get("request_goodput"),
    }


def dispatch(result, schedule, expected, rate):
    offsets = schedule["planned_offsets_s"]
    starts = result.get("start_times", [])
    queue = result.get("queue_times", [])
    origin = schedule["perf_origin"]
    complete = len(starts) == len(offsets) == len(queue) == expected
    finite = all(math.isfinite(value) for value in [origin, *offsets, *starts, *queue])
    if not complete or not finite or not starts or any(start <= 0 for start in starts):
        return {"passed": False, "reason": "missing or invalid client dispatch timestamps"}
    nominal = expected / rate
    realized = max(starts) - origin
    lags = [start - origin - planned for start, planned in zip(starts, offsets)]
    lag_p99 = percentile(lags, .99)
    queue_p99 = percentile(queue, .99)
    duration_error = abs(realized - nominal) / nominal
    passed = (duration_error <= .02 and lag_p99 <= .020 and max(lags) <= .100
              and min(lags) >= -.020 and queue_p99 <= .010
              and all(delay >= -.000001 for delay in queue))
    return {
        "passed": passed, "nominal_send_s": nominal, "realized_send_s": realized,
        "realized_rps": expected / realized if realized > 0 else None,
        "duration_relative_error": duration_error, "lag_p99_ms": lag_p99 * 1000,
        "lag_max_ms": max(lags) * 1000, "client_queue_p99_ms": queue_p99 * 1000,
        "first_send_epoch": schedule["wall_origin"] + min(starts) - origin,
        "last_send_epoch": schedule["wall_origin"] + realized,
    }



def native_workload(count, rate, seed):
    """Fingerprint the pinned native CLI inputs; it does not export raw prompts."""
    protocol = {
        "model": STUDY["model"], "revision": STUDY["revision"], "vllm": STUDY["vllm"],
        "dataset": "random", "backend": "openai-chat", "seed": seed,
        "num_prompts": count, "request_rate": rate, "burstiness": 1.0,
        "input_len": STUDY["input_tokens"], "output_len": STUDY["output_tokens"],
        "random_range_ratio": 0.0, "temperature": 0, "ignore_eos": True,
        "num_warmups": 0, "max_concurrency": None,
    }
    digest = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return {"protocol": protocol, "native_protocol_sha256": digest}


def native_dispatch(result, timing, expected, rate):
    """Use the native client's observed send times, on the host monotonic clock."""
    starts = result.get("start_times") or []
    queues = result.get("queue_times") or []
    if not isinstance(starts, list) or len(starts) != expected or any(
            not isinstance(ts, (int, float)) or not math.isfinite(ts) or ts <= 0 for ts in starts):
        return {"passed": None, "reason": "native request timestamps unavailable"}
    first, last = min(starts), max(starts)
    span = last - first
    nominal = (expected - 1) / rate
    if span <= 0 or nominal <= 0:
        return {"passed": False, "reason": "invalid native send interval"}
    epoch_offset = timing["wall_origin"] - timing["perf_origin"]
    latencies = result.get("latencies", [])
    completion = max((start + latency for start, latency in zip(starts, latencies)
                      if math.isfinite(latency) and latency >= 0), default=last)
    queue_p99 = percentile(queues, .99) if isinstance(queues, list) and len(queues) == expected and all(
        isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 for value in queues) else None
    duration_error = abs(span - nominal) / nominal
    passed = (False if duration_error > .02 or (queue_p99 is not None and queue_p99 > .010)
              else None if queue_p99 is None else True)
    return {
        "passed": passed, "nominal_send_s": nominal, "realized_send_s": span,
        "realized_rps": (expected - 1) / span, "duration_relative_error": duration_error,
        "client_queue_p99_ms": queue_p99 * 1000 if queue_p99 is not None else None,
        "first_send_epoch": epoch_offset + first, "last_send_epoch": epoch_offset + last,
        "completion_epoch": epoch_offset + max(last, completion),
        "schedule_verification": "realized_native_rate",
    }

def queue_assessment(samples, first, last, *, short=False):
    """Detect persistent growth over three equal windows after the first 20%."""
    if last <= first:
        raise ValueError("invalid send window")
    start = first + .2 * (last - first)
    width = (last - start) / 3
    windows = [[], [], []]
    usable = sorted((ts, val) for ts, val in samples if start <= ts <= last
                    and math.isfinite(val) and val >= 0)
    gaps = [b[0] - a[0] for a, b in zip(usable, usable[1:])]
    for timestamp, waiting in usable:
        windows[min(2, int((timestamp - start) / width))].append(waiting)
    if (not all(len(window) >= (1 if short else 3) for window in windows)
            or len(usable) < math.floor(.95 * (last - start))
            or max(gaps, default=0) > 3 or usable[0][0] - start > 3
            or last - usable[-1][0] > 3):
        return {"observable": False, "growth": None, "samples": len(usable)}
    levels = [median(window) for window in windows]
    growing = levels[2] - levels[0] >= 3 and all(
        right - left >= 1 for left, right in zip(levels, levels[1:])
    )
    return {"observable": True, "growth": growing, "window_medians": levels, "samples": len(usable)}
