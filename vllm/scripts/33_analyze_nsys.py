#!/usr/bin/env python3

import csv
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path.home() / "dev/article2-evidence"
NSYS = ROOT / "nsys-analysis"

configs = ["default", "b8192_s96"]

summaries = []
families = []
kernels = []
apis = []

def classify(name):
    n = name.lower()

    if "flash" in n and (
        "fwd" in n or "attention" in n
    ):
        return "FlashAttention"

    if "gemm" in n or "gemv" in n:
        return "GEMM/GEMV"

    if "reshape_and_cache" in n:
        return "KV cache update"

    if "norm" in n:
        return "Normalization"

    if "silu" in n or "gelu" in n:
        return "Activation"

    if "triton" in n:
        return "Other Triton"

    return "Other"

for config in configs:

    db = NSYS / config / "profile.sqlite"

    assert db.is_file(), db

    conn = sqlite3.connect(
        db.resolve().as_uri() + "?mode=ro",
        uri=True
    )

    count, total_ns, invalid = conn.execute("""
        SELECT
            COUNT(*),
            SUM(end-start),
            SUM(CASE WHEN end < start THEN 1 ELSE 0 END)
        FROM CUPTI_ACTIVITY_KIND_KERNEL
    """).fetchone()

    assert count > 0
    assert invalid == 0

    devices = conn.execute("""
        SELECT COUNT(DISTINCT deviceId)
        FROM CUPTI_ACTIVITY_KIND_KERNEL
    """).fetchone()[0]

    assert devices == 1

    # Union of GPU kernel execution intervals.
    # Overlapping kernels are counted only once.

    first = None
    last = None
    current_start = None
    current_end = None
    busy_ns = 0
    max_gap_ns = 0

    for start, end in conn.execute("""
        SELECT start, end
        FROM CUPTI_ACTIVITY_KIND_KERNEL
        ORDER BY start, end
    """):

        if first is None:
            first = start
            current_start = start
            current_end = end

        elif start <= current_end:
            current_end = max(current_end, end)

        else:
            busy_ns += current_end - current_start

            max_gap_ns = max(
                max_gap_ns,
                start - current_end
            )

            current_start = start
            current_end = end

        last = end if last is None else max(last, end)

    busy_ns += current_end - current_start

    span_ns = last - first

    assert 0 < busy_ns <= span_ns

    summaries.append({
        "config": config,
        "kernel_count": count,
        "kernel_sum_s": total_ns / 1e9,
        "kernel_mean_us": total_ns / count / 1000,
        "kernel_span_s": span_ns / 1e9,
        "kernel_union_s": busy_ns / 1e9,
        "kernel_gap_s": (span_ns-busy_ns) / 1e9,
        "kernel_active_pct": 100 * busy_ns / span_ns,
        "max_kernel_gap_ms": max_gap_ns / 1e6,
    })

    grouped = defaultdict(lambda: [0, 0])

    for name, calls, duration in conn.execute("""
        SELECT
            COALESCE(d.value, s.value, '<unknown>'),
            COUNT(*),
            SUM(k.end-k.start)
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds d
            ON k.demangledName = d.id
        LEFT JOIN StringIds s
            ON k.shortName = s.id
        GROUP BY 1
        ORDER BY 3 DESC
    """):

        family = classify(name)

        kernels.append({
            "config": config,
            "family": family,
            "kernel": name,
            "calls": calls,
            "total_s": duration / 1e9,
            "mean_us": duration / calls / 1000,
            "share_pct": 100 * duration / total_ns,
        })

        grouped[family][0] += calls
        grouped[family][1] += duration

    assert sum(v[0] for v in grouped.values()) == count
    assert sum(v[1] for v in grouped.values()) == total_ns

    for family, (calls, duration) in grouped.items():

        families.append({
            "config": config,
            "family": family,
            "calls": calls,
            "total_s": duration / 1e9,
            "mean_us": duration / calls / 1000,
            "share_pct": 100 * duration / total_ns,
        })

    for name, calls, duration in conn.execute("""
        SELECT
            COALESCE(s.value, '<unknown>'),
            COUNT(*),
            SUM(r.end-r.start)
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        LEFT JOIN StringIds s
            ON r.nameId = s.id
        GROUP BY 1
        ORDER BY 3 DESC
    """):

        apis.append({
            "config": config,
            "api": name,
            "calls": calls,
            "total_s": duration / 1e9,
            "mean_us": duration / calls / 1000,
        })

    conn.close()

def save_csv(filename, rows):

    path = ROOT / filename

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)

save_csv("nsys_summary.csv", summaries)
save_csv("nsys_kernel_families.csv", families)
save_csv("nsys_kernels_full.csv", kernels)
save_csv("nsys_cuda_api.csv", apis)

print("\n=== GPU EXECUTION SUMMARY ===")

for key in summaries[0]:

    if key == "config":
        continue

    d = summaries[0][key]
    c = summaries[1][key]

    print(
        f"{key:<25} "
        f"{d:12.4f} {c:12.4f} "
        f"{100*(c/d-1) if d else 0:+9.2f}%"
    )

print("\n=== KERNEL FAMILY COMPARISON ===")

print(
    f"{'Family':<22} {'Config':<14} "
    f"{'Calls':>9} {'Total s':>9} "
    f"{'Mean us':>9} {'Share%':>9}"
)

for r in sorted(
    families,
    key=lambda r: (r["family"], r["config"])
):

    print(
        f"{r['family']:<22} "
        f"{r['config']:<14} "
        f"{r['calls']:9} "
        f"{r['total_s']:9.3f} "
        f"{r['mean_us']:9.3f} "
        f"{r['share_pct']:9.2f}"
    )

print("\n=== TOP CUDA API EVENTS ===")

for config in configs:

    print("\n", config)

    rows = sorted(
        [r for r in apis if r["config"] == config],
        key=lambda r: -r["total_s"]
    )

    for r in rows[:8]:

        print(
            f"{r['api']:<30} "
            f"{r['calls']:9} "
            f"{r['total_s']:9.4f}s "
            f"{r['mean_us']:10.3f}us"
        )

print("\nNSIGHT_ANALYSIS_COMPLETE")
