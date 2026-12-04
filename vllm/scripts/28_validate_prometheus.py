#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

METRICS = [
    "up",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions_total",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_queue_time_seconds_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count",
    "vllm:request_decode_time_seconds_sum",
    "vllm:request_decode_time_seconds_count",
]


def query(base, metric, start, end):

    duration = max(1, math.ceil(end - start) + 1)

    params = urlencode({
        "query": f'{metric}{{job="vllm"}}[{duration}s]',
        "time": end,
    })

    url = f"{base}/api/v1/query?{params}"

    with urlopen(url, timeout=15) as response:
        result = json.load(response)

    if result["status"] != "success":
        raise RuntimeError(result)

    series = result["data"]["result"]

    for item in series:
        item["values"] = [
            [t, v]
            for t, v in item["values"]
            if start <= t <= end
        ]

    return series


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("point_dir", type=Path)
    parser.add_argument("--port", type=int, default=19090)
    args = parser.parse_args()

    point = args.point_dir

    start = float(
        (point / "benchmark-wrapper-start.txt").read_text()
    )

    end = float(
        (point / "benchmark-wrapper-end.txt").read_text()
    )

    assert end > start

    base = f"http://127.0.0.1:{args.port}"

    data = {
        metric: query(base, metric, start, end)
        for metric in METRICS
    }

    (point / "prometheus-window.json").write_text(
        json.dumps(data, indent=2)
    )

    up_series = data["up"]

    if len(up_series) != 1:
        raise RuntimeError("Expected exactly one vLLM target")

    up = up_series[0]["values"]

    timestamps = sorted(
        float(t) for t, v in up
        if float(v) == 1
    )

    expected = max(1, math.floor(end - start))

    coverage = min(
        1.0, len(timestamps) / expected
    )

    gaps = [
        b - a
        for a, b in zip(
            timestamps, timestamps[1:]
        )
    ]

    max_gap = max(gaps, default=0)

    missing = [
        name for name, series in data.items()
        if not any(s["values"] for s in series)
    ]

    boundary_ok = bool(
        timestamps
        and timestamps[0] - start <= 3
        and end - timestamps[-1] <= 3
    )

    passed = (
        coverage >= 0.95
        and max_gap <= 3
        and boundary_ok
        and not missing
        and all(float(v) == 1 for _, v in up)
    )

    summary = {
        "window_type": "benchmark_wrapper",
        "window_seconds": end - start,
        "expected_scrapes_approx": expected,
        "successful_scrapes": len(timestamps),
        "coverage_pct": coverage * 100,
        "max_gap_seconds": max_gap,
        "boundary_ok": boundary_ok,
        "missing_metrics": missing,
        "passed": passed,
    }

    (point / "prometheus-validation.json").write_text(
        json.dumps(summary, indent=2)
    )

    print(json.dumps(summary, indent=2))

    if not passed:
        raise SystemExit(
            "ERROR: Prometheus evidence validation failed"
        )


if __name__ == "__main__":
    main()
