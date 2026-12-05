#!/usr/bin/env python3

import csv
import json
import statistics
import tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path.home() / "dev/article2-evidence"
ARCHIVE = next(
    (ROOT / "article2-final-handoff").glob("024*.tar.gz")
)

rows = []
timeseries = []

def samples(data, metric):
    series = data[metric]
    assert len(series) == 1, metric

    return {
        float(t): float(v)
        for t, v in series[0]["values"]
    }

def counter_delta(values):
    v = [values[t] for t in sorted(values)]

    assert len(v) >= 2
    assert all(b >= a for a, b in zip(v, v[1:])), \
        "Counter reset detected"

    return v[-1] - v[0]

def histogram_mean_ms(data, name):
    sums = samples(data, name + "_sum")
    counts = samples(data, name + "_count")

    common = sorted(sums.keys() & counts.keys())

    delta_sum = counter_delta({
        t: sums[t] for t in common
    })

    delta_count = counter_delta({
        t: counts[t] for t in common
    })

    mean = (
        1000 * delta_sum / delta_count
        if delta_count else None
    )

    return mean, int(delta_count)

with tarfile.open(ARCHIVE, "r|gz") as tar:

    for member in tar:

        if not member.name.endswith(
            "/prometheus-window.json"
        ):
            continue

        path = Path(member.name)

        rep = path.parent.parent.parent.name
        config = path.parent.parent.name
        rate = int(path.parent.name.split("_")[1])

        data = json.load(tar.extractfile(member))

        running = samples(
            data, "vllm:num_requests_running"
        )

        waiting = samples(
            data, "vllm:num_requests_waiting"
        )

        cache = samples(
            data, "vllm:kv_cache_usage_perc"
        )

        preemptions = counter_delta(samples(
            data, "vllm:num_preemptions_total"
        ))

        common = sorted(
            running.keys() &
            waiting.keys() &
            cache.keys()
        )

        active = [
            t for t in common
            if running[t] + waiting[t] > 0
        ]

        assert active, member.name

        limit = 96 if config == "b8192_s96" else 256

        queue_ms, queue_n = histogram_mean_ms(
            data, "vllm:request_queue_time_seconds"
        )

        prefill_ms, prefill_n = histogram_mean_ms(
            data, "vllm:request_prefill_time_seconds"
        )

        decode_ms, decode_n = histogram_mean_ms(
            data, "vllm:request_decode_time_seconds"
        )

        row = {
            "repetition": rep,
            "config": config,
            "rate": rate,
            "total_samples": len(common),
            "active_samples": len(active),
            "running_mean": statistics.mean(
                running[t] for t in active
            ),
            "running_max": max(
                running[t] for t in active
            ),
            "waiting_mean": statistics.mean(
                waiting[t] for t in active
            ),
            "waiting_max": max(
                waiting[t] for t in active
            ),
            "sequence_limit_reached_pct":
                100 * sum(
                    running[t] >= limit for t in active
                ) / len(active),
            "queue_positive_pct":
                100 * sum(
                    waiting[t] > 0 for t in active
                ) / len(active),
            "kv_cache_max_raw": max(
                cache[t] for t in common
            ),
            "preemptions": preemptions,
            "queue_mean_ms": queue_ms,
            "prefill_mean_ms": prefill_ms,
            "decode_mean_ms": decode_ms,
            "queue_observations": queue_n,
            "prefill_observations": prefill_n,
            "decode_observations": decode_n,
        }

        rows.append(row)

        for t in common:
            timeseries.append({
                "repetition": rep,
                "config": config,
                "rate": rate,
                "elapsed_s": t - active[0],
                "running": running[t],
                "waiting": waiting[t],
                "kv_cache_raw": cache[t],
            })

assert len(rows) == 18, len(rows)

rows.sort(
    key=lambda r: (
        r["repetition"], r["config"], r["rate"]
    )
)

def save_csv(name, records):
    path = ROOT / name
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )
        writer.writeheader()
        writer.writerows(records)
    print("Saved:", path)

save_csv("prometheus_summary.csv", rows)
save_csv("prometheus_timeseries.csv", timeseries)

groups = defaultdict(list)

for r in rows:
    groups[(r["config"], r["rate"])].append(r)

print("\n=== SCHEDULER OCCUPANCY ===")

print(
    f"{'Config':<14} {'RPS':>4} "
    f"{'RunAvg':>8} {'RunMax':>8} "
    f"{'WaitAvg':>8} {'WaitMax':>8} "
    f"{'AtCap%':>8} {'Preempt':>8}"
)

for (config, rate), g in sorted(groups.items()):

    assert len(g) == 3

    mean = lambda k: statistics.mean(
        r[k] for r in g
    )

    print(
        f"{config:<14} {rate:4} "
        f"{mean('running_mean'):8.2f} "
        f"{max(r['running_max'] for r in g):8.0f} "
        f"{mean('waiting_mean'):8.2f} "
        f"{max(r['waiting_max'] for r in g):8.0f} "
        f"{mean('sequence_limit_reached_pct'):8.2f} "
        f"{sum(r['preemptions'] for r in g):8.0f}"
    )

print("\n=== SERVER-SIDE REQUEST LATENCY ===")

print(
    f"{'Config':<14} {'RPS':>4} "
    f"{'Queue ms':>10} {'Prefill ms':>11} "
    f"{'Decode ms':>11} {'KV max raw':>11}"
)

for (config, rate), g in sorted(groups.items()):

    mean = lambda k: statistics.mean(
        r[k] for r in g
    )

    print(
        f"{config:<14} {rate:4} "
        f"{mean('queue_mean_ms'):10.2f} "
        f"{mean('prefill_mean_ms'):11.2f} "
        f"{mean('decode_mean_ms'):11.2f} "
        f"{max(r['kv_cache_max_raw'] for r in g):11.4f}"
    )

print("\n=== HISTOGRAM OBSERVATION COUNTS ===")

for r in rows:
    print(
        r["repetition"],
        r["config"],
        r["rate"],
        "queue:", r["queue_observations"],
        "prefill:", r["prefill_observations"],
        "decode:", r["decode_observations"]
    )

print("\nPROMETHEUS_ANALYSIS_COMPLETE")
