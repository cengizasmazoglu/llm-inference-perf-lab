"""Summarize CUDA kernel activity from a diagnostic Nsight SQLite export."""
import argparse
from collections import defaultdict
from pathlib import Path
import sqlite3

from .runtime import write_json


def family(name):
    lower = name.lower()
    if any(marker in lower for marker in ("flash_fwd", "flashattn", "flash_attn", "flash::")):
        return "flash_attention"
    if any(marker in lower for marker in ("gemm", "matmul", "cublas")):
        return "matrix_multiply"
    if any(marker in lower for marker in ("reshape_and_cache", "kv_cache", "paged_attention")):
        return "kv_cache_or_paged_attention"
    return "other"


def summarize(database, flash_version):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        rows = connection.execute("""
            SELECT k.start, k.end, s.value
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            LEFT JOIN StringIds AS s ON s.id = k.demangledName
            ORDER BY k.start, k.end
        """)
        families = defaultdict(lambda: {"count": 0, "kernel_sum_ns": 0})
        first = end = active = 0
        for i, (start, stop, name) in enumerate(rows):
            if stop < start:
                raise ValueError("negative duration in CUDA trace")
            if i == 0:
                first = end = start
            active += max(0, stop - max(start, end))
            end = max(end, stop)
            name_group = family(name or "")
            families[name_group]["count"] += 1
            families[name_group]["kernel_sum_ns"] += stop - start
    if not families:
        raise ValueError("no recorded CUDA kernels")
    span = end - first
    return {
        "diagnostic_only": True, "observed_flash_version": flash_version,
        "kernel_timeline_span_ns": span, "kernel_union_ns": active,
        "active_fraction_of_kernel_span": active / span if span else None,
        "kernel_families": dict(families),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--flash-version", type=int, choices=(2, 3), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    write_json(args.output, summarize(args.sqlite, args.flash_version))


if __name__ == "__main__":
    main()
