"""Derive exploratory scheduling pressure from aligned Prometheus scrapes."""
import math

from .design import STUDY


RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting_by_reason"
CACHE = "vllm:kv_cache_usage_perc"
PREEMPTIONS = "vllm:num_preemptions_total"
ITERATIONS = "vllm:iteration_tokens_total_count"
BUCKETS = "vllm:iteration_tokens_total_bucket"
PRESSURE_METRICS = (WAITING, ITERATIONS, BUCKETS)


def series(telemetry, metric, **labels):
    # The study uses one engine. Multiple matching series are ambiguous.
    matches = [item["values"] for item in telemetry.get(metric, ())
               if all(item.get("labels", {}).get(key) == value for key, value in labels.items())]
    if len(matches) != 1:
        return {}
    result = {}
    for ts, raw in matches[0]:
        value = float(raw)
        if math.isfinite(value) and value >= 0:
            result[float(ts)] = value
    return result


def bucket_at(telemetry, boundary):
    for row in telemetry.get(BUCKETS, ()):
        label = row.get("labels", {}).get("le")
        if label is not None and float(label) == boundary:
            return series(telemetry, BUCKETS, le=label)
    return {}


def assessment(telemetry, first, last, sequence_limit):
    start = first + .2 * (last - first)
    running = series(telemetry, RUNNING)
    waiting = series(telemetry, WAITING, reason="capacity")
    cache = series(telemetry, CACHE)
    preempt = series(telemetry, PREEMPTIONS)
    up = series(telemetry, "up")
    times = sorted(ts for ts in running.keys() & waiting.keys() & cache.keys() & preempt.keys()
                   if start <= ts <= last and up.get(ts) == 1)
    result = {"samples": len(times), "sequence": None, "token": None}
    if len(times) < STUDY["expansion_min_samples"]:
        return result | {"reason": "insufficient_aligned_scrapes"}
    preemptions = [value for ts, value in sorted(preempt.items()) if first - 2 <= ts <= last]
    cache_max = max(value for ts, value in cache.items() if first <= ts <= last)
    if any(b < a for a, b in zip(preemptions, preemptions[1:])):
        return result | {"reason": "preemption_counter_reset"}
    headroom = (cache_max < STUDY["expansion_kv_limit"] and preemptions[0] == preemptions[-1])
    near_limit = math.ceil(sequence_limit * STUDY["expansion_sequence_fraction"])
    joint = sum(running[ts] >= near_limit and waiting[ts] > 0 for ts in times)
    required = max(STUDY["expansion_min_joint_samples"],
                   math.ceil(len(times) * STUDY["expansion_queue_fraction"]))
    result |= {"sequence": headroom and joint >= required, "sequence_waiting_samples": joint,
               "sequence_waiting_required": required, "kv_headroom": headroom}
    if not headroom:
        return result | {"token": False, "reason": "kv_pressure_or_preemptions"}

    # Prometheus buckets count values <= le. Integer token counts >= 7373
    # therefore equal the total count minus the inclusive le=7372 bucket.
    counts = series(telemetry, ITERATIONS)
    below = bucket_at(telemetry, STUDY["expansion_token_bucket"])
    if not counts or not below:
        return result | {"reason": "iteration_histogram_missing"}
    counter_times = [ts for ts in times if ts in counts and ts in below]
    for a, b in zip(counter_times, counter_times[1:]):
        if counts[b] < counts[a] or below[b] < below[a]:
            return result | {"reason": "iteration_histogram_counter_reset"}
    intervals = [(a, b) for a, b in zip(times, times[1:]) if b - a <= 1.5]
    observed = near = congested = congested_observed = congested_nonempty = total_observed = 0
    for a, b in intervals:
        queued = waiting[a] > 0 and waiting[b] > 0
        congested += queued
        if a not in counts or b not in counts or a not in below or b not in below:
            continue
        total, low = counts[b] - counts[a], below[b] - below[a]
        if low > total or not total.is_integer() or not low.is_integer():
            return result | {"reason": "iteration_histogram_invalid"}
        total_observed += int(total)
        congested_observed += queued
        if not queued or total == 0:
            continue
        congested_nonempty += 1
        observed += int(total)
        near += int(total - low)
    required_intervals = STUDY["expansion_token_intervals"]
    result |= {"congested_intervals": congested, "histogram_intervals": congested_observed,
               "histogram_nonempty_intervals": congested_nonempty,
               "queued_iteration_count": observed, "queued_near_budget_count": near}
    # Sparse counter data cannot establish a negative trigger, even when the
    # visible queue is light. A fully observed empty histogram is also unknown.
    covered = sum(a in counts and b in counts and a in below and b in below for a, b in intervals)
    if (len(counter_times) < STUDY["expansion_min_samples"]
            or covered < required_intervals or total_observed == 0):
        return result | {"reason": "iteration_histogram_unobserved"}
    if congested >= required_intervals and (congested_observed < required_intervals
                                             or congested_nonempty < required_intervals):
        return result | {"reason": "too_few_observed_queued_intervals"}
    if congested_observed != congested:
        return result | {"reason": "missing_queued_histogram_intervals"}
    result["token"] = (congested_nonempty >= required_intervals and observed > 0
                       and near / observed >= STUDY["expansion_token_fraction"])
    return result
