#!/usr/bin/env python3

import argparse
import csv
import json
import math
import tarfile
from pathlib import Path, PurePosixPath
from statistics import mean

SLOS = {
    "primary": (500, 25),
    "secondary": (1000, 50),
}


def analyze(d, experiment, config, rate, repetition):

    n = d["num_prompts"]
    duration = d["duration"]

    if n <= 0 or duration <= 0:
        raise ValueError("Invalid benchmark size or duration")

    required = (
        "ttfts", "latencies", "output_lens",
        "input_lens", "errors"
    )

    for key in required:
        if len(d[key]) != n:
            raise ValueError(f"Invalid array length: {key}")

    requests = []
    failed = 0

    for i in range(n):

        if d["errors"][i]:
            failed += 1
            continue

        ttft = d["ttfts"][i] * 1000
        e2el = d["latencies"][i] * 1000
        output_len = d["output_lens"][i]

        if output_len < 2:
            raise ValueError("TPOT undefined for output < 2 tokens")

        tpot = (e2el - ttft) / (output_len - 1)

        if not all(
            math.isfinite(x) and x >= 0
            for x in (ttft, tpot)
        ):
            raise ValueError("Invalid latency measurement")

        requests.append((ttft, tpot))

    assert failed == d["failed"]
    assert len(requests) == d["completed"]

    row = {
        "experiment": experiment,
        "repetition": repetition,
        "config": config,
        "rate": rate,
        "submitted": n,
        "completed": d["completed"],
        "failed": failed,
        "duration_s": duration,
        "throughput": d["request_throughput"],
        "mean_input_tokens": mean(d["input_lens"]),
        "mean_output_tokens": mean(d["output_lens"]),
        "p95_ttft_ms": d["p95_ttft_ms"],
        "p95_tpot_ms": d["p95_tpot_ms"],
        "mean_tpot_recomputed_ms": mean(
            tpot for _, tpot in requests
        ),
    }

    for name, (ttft_limit, tpot_limit) in SLOS.items():

        compliant = 0
        ttft_only = 0
        tpot_only = 0
        both = 0

        for ttft, tpot in requests:

            ttft_ok = ttft <= ttft_limit
            tpot_ok = tpot <= tpot_limit

            if ttft_ok and tpot_ok:
                compliant += 1
            elif not ttft_ok and tpot_ok:
                ttft_only += 1
            elif ttft_ok and not tpot_ok:
                tpot_only += 1
            else:
                both += 1

        assert (
            compliant + ttft_only + tpot_only
            + both + failed
        ) == n

        row.update({
            f"{name}_compliant": compliant,
            f"{name}_attainment_pct": 100 * compliant / n,
            f"{name}_goodput": compliant / duration,
            f"{name}_ttft_only_fail": ttft_only,
            f"{name}_tpot_only_fail": tpot_only,
            f"{name}_both_fail": both,
        })

    reported = d["request_goodput"]
    calculated = row["primary_goodput"]

    row["reported_goodput"] = reported
    row["goodput_verified"] = math.isclose(
        reported,
        calculated,
        rel_tol=1e-6,
        abs_tol=0.0051,
    )

    return row


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []

    for archive in sorted(
        args.archive_dir.glob("0*.tar.gz")
    ):

        experiment = archive.name.split("_")[0]

        with tarfile.open(archive, "r:gz") as tar:

            for member in tar:

                if not member.isfile():
                    continue

                path = PurePosixPath(member.name)

                if path.name != "benchmark.json":
                    continue

                if not path.parent.name.startswith("rate_"):
                    continue

                config = path.parent.parent.name
                repetition = next(
                    (
                        int(part[4:])
                        for part in path.parts
                        if part.startswith("rep_")
                    ),
                    0
                )
                rate = float(
                    path.parent.name.removeprefix("rate_")
                )

                d = json.load(tar.extractfile(member))

                rows.append(
                    analyze(d, experiment, config, rate, repetition)
                )

    if not rows:
        raise RuntimeError("No benchmark results found")

    rows.sort(key=lambda r: (
        r["experiment"], r["repetition"], r["config"], r["rate"]
    ))

    print(
        f"{'Exp':<5} {'Rep':>4} {'Config':<15} {'Rate':>5} "
        f"{'Primary%':>9} {'PrimaryGP':>10} "
        f"{'Second%':>9} {'SecondGP':>9} "
        f"{'TTFTfail':>8} {'TPOTfail':>8} "
        f"{'Both':>5} {'Verify':>7}"
    )

    for r in rows:

        print(
            f"{r['experiment']:<5} "
            f"{r['repetition']:4} "
            f"{r['config']:<15} "
            f"{r['rate']:5.0f} "
            f"{r['primary_attainment_pct']:9.2f} "
            f"{r['primary_goodput']:10.2f} "
            f"{r['secondary_attainment_pct']:9.2f} "
            f"{r['secondary_goodput']:9.2f} "
            f"{r['primary_ttft_only_fail']:8} "
            f"{r['primary_tpot_only_fail']:8} "
            f"{r['primary_both_fail']:5} "
            f"{'OK' if r['goodput_verified'] else 'FAIL':>7}"
        )

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    verified = sum(r["goodput_verified"] for r in rows)

    print(f"\nBenchmark points: {len(rows)}")
    print(f"Goodput verified: {verified}/{len(rows)}")
    print(f"Mean input tokens: {mean(r['mean_input_tokens'] for r in rows):.2f}")
    print(f"CSV: {args.output}")

    if verified != len(rows):
        raise SystemExit("ERROR: Goodput verification failed")


if __name__ == "__main__":
    main()
