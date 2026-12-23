import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path, PurePosixPath
from statistics import mean, stdev
import tarfile

from .design import STUDY, SEEDS, Cell
from .pressure import assessment
from .measurement import cost, dispatch, native_dispatch, native_workload, queue_assessment, score
from .run import qualifies
from .runtime import METRICS, read_json, samples, write_json


def historic(archive):
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if (member.isfile() and path.name == "benchmark.json"
                    and path.parent.name.startswith("rate_")):
                data = json.load(tar.extractfile(member))
                row = score(data, data["num_prompts"], STUDY["gpu"]["a100"]["reference_rate"])
                reported = data["request_goodput"]
                yield {
                    "point": str(path.parent), "requests": data["num_prompts"],
                    "goodput_verified": abs(row["request_goodput"] - reported) <= .0051,
                    **row,
                }


def point_rows(root, session):
    for path in sorted(root.glob("points/*/*/point.json")):
        row = read_json(path)
        row.update({"gpu": session["gpu"], "hourly_rate": session["hourly_rate"]})
        directory = path.parent
        launch = root / row["launch"]
        row["measurement_valid"] = False
        row["queue"] = {"growth": None}
        row["metrics"] = {}
        saved = directory / "result.json"
        row["recorded_summary"] = saved.is_file()
        record = {}
        if saved.is_file():
            try:
                record = read_json(saved)
                row["error"] = record.get("error")
            except (OSError, ValueError, TypeError) as error:
                row["recorded_summary"] = False
                row["error"] = str(error)
        if not (directory / "benchmark.json").is_file():
            yield row
            continue
        try:
            raw = read_json(directory / "benchmark.json")
            row["metrics"] = score(raw, row["count"], row["hourly_rate"])
        except (OSError, KeyError, ValueError, TypeError):
            row["error"] = "malformed or incomplete detailed benchmark data"
            yield row
            continue
        if session.get("benchmark_client") == "native_vllm_cli":
            # Native results remain useful even when optional monitoring failed.
            row["measurement_valid"] = row["metrics"]["evidence_valid"]
            row["dispatch"] = {"passed": None}
            row["effective_config_present"] = (launch / "effective.json").is_file()
            expected = native_workload(row["count"], row["rate"], row["seed"])
            workload = directory / "native-workload.json"
            try:
                if read_json(workload) != expected:
                    row["measurement_valid"] = False
                    row["error"] = "native benchmark protocol differs from planned workload"
                else:
                    row["fingerprints"] = {"native_protocol_sha256": expected["native_protocol_sha256"]}
                row["dispatch"] = native_dispatch(raw, read_json(directory / "timing.json"),
                                                  row["count"], row["rate"])
                if row["dispatch"]["passed"] is False:
                    row["measurement_valid"] = False
            except (OSError, KeyError, ValueError, TypeError) as error:
                row["observability_error"] = str(error)
                row["dispatch"] = {"passed": None}
            first = row["dispatch"].get("first_send_epoch")
            last = row["dispatch"].get("last_send_epoch")
            try:
                telemetry = read_json(directory / "prometheus.json")
                if first is not None and saved.is_file() and record.get("scrapes_valid"):
                    row["queue"] = queue_assessment(
                        samples(telemetry.get("vllm:num_requests_waiting", [])), first, last,
                        short=row["phase"] in ("screen", "profile"),
                    )
                    row["observability"] = telemetry_summary(telemetry, first, last)
                    if row["phase"] == "screen":
                        effective = read_json(launch / "effective.json")
                        cap = effective["scheduler"]["max_num_seqs"]
                        row["expansion_pressure"] = assessment(telemetry, first, last, cap)
            except (OSError, KeyError, ValueError, TypeError) as error:
                row["telemetry_error"] = str(error)
            yield row
            continue
        schedule = directory / "schedule.json"
        prom = directory / "prometheus.json"
        if not schedule.is_file() or not prom.is_file() or not saved.is_file():
            yield row
            continue
        try:
            workload = read_json(schedule)
            row["fingerprints"] = {k: workload[k] for k in ("prompt_sha256", "arrival_sha256")}
            row["dispatch"] = dispatch(raw, workload, row["count"], row["rate"])
            telemetry = read_json(prom)
        except (OSError, KeyError, ValueError, TypeError):
            row["error"] = "malformed dispatch or Prometheus evidence"
            yield row
            continue
        first = row["dispatch"].get("first_send_epoch")
        last = row["dispatch"].get("last_send_epoch")
        if first is not None and all(key in telemetry for key in METRICS):
            row["queue"] = queue_assessment(
                samples(telemetry["vllm:num_requests_waiting"]), first, last,
                short=row["phase"] in ("screen", "profile"),
            )
            row["observability"] = telemetry_summary(telemetry, first, last)
        effective_path = launch / "effective.json"
        row["effective_config_present"] = effective_path.is_file()
        if row["phase"] == "screen":
            row["expansion_pressure"] = record.get("pressure")
            config = read_json(effective_path).get("scheduler", {}) if effective_path.is_file() else {}
            cap = config.get("max_num_active_seqs") or config.get("max_num_seqs")
            if first is not None and cap and row.get("expansion_pressure") is not None:
                row["expansion_pressure"] = assessment(telemetry, first, last, cap)
        row["measurement_valid"] = (
            row["effective_config_present"] and row["metrics"]["evidence_valid"]
            and row["dispatch"]["passed"] and row["queue"].get("observable", False)
            and record.get("scrapes_valid", False) and not record.get("missing_metrics")
        )
        yield row


def telemetry_summary(telemetry, first, last):
    def window(metric):
        return [value for timestamp, value in samples(telemetry.get(metric, [])) if first <= timestamp <= last]

    def delta(metric):
        values = window(metric)
        if len(values) < 2 or any(b < a for a, b in zip(values, values[1:])):
            return None
        return values[-1] - values[0]

    result = {}
    for key, metric in (("running", "vllm:num_requests_running"),
                        ("waiting", "vllm:num_requests_waiting"),
                        ("kv_cache", "vllm:kv_cache_usage_perc")):
        values = window(metric)
        result[f"{key}_max"] = max(values, default=None)
        result[f"{key}_mean"] = mean(values) if values else None
    result["preemptions"] = delta("vllm:num_preemptions_total")
    for phase in ("queue", "prefill", "decode"):
        n = delta(f"vllm:request_{phase}_time_seconds_count")
        total = delta(f"vllm:request_{phase}_time_seconds_sum")
        result[f"{phase}_mean_ms"] = 1000 * total / n if n and total is not None else None
    return result


def match_workloads(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["phase"] in ("screen", "formal", "fallback") and row.get("fingerprints"):
            kind = "screen" if row["phase"] == "screen" else "formal"
            groups[(kind, row["rate"], row["seed"], row["count"])].append(row)
    conflicts = []
    for key, group in sorted(groups.items()):
        expected = {tuple(sorted(row["fingerprints"].items())) for row in group}
        if len(expected) > 1:
            conflicts.append({"kind": key[0], "rate": key[1], "seed": key[2], "count": key[3],
                              "points": [[row["gpu"], row["config"], row["phase"]] for row in group]})
            for row in group:
                row["measurement_valid"] = False
                row["error"] = "matched workload evidence differs"
    return conflicts


def aggregate(rows, plans):
    groups = defaultdict(list)
    for row in rows:
        if row["phase"] in ("formal", "fallback"):
            groups[(row["gpu"], row["phase"], row["config"], row["rate"])].append(row)
    for gpu, plan in plans.items():
        for cell in plan["cells"]:
            groups.setdefault((gpu, "formal", cell["config"], cell["rate"]), [])
    summary = []
    for (gpu, phase, config, rate), points in sorted(groups.items()):
        seeds = sorted(row["seed"] for row in points)
        valid = [row for row in points if row["measurement_valid"]]
        complete = seeds == sorted(SEEDS)
        confirmed = complete and all(qualifies(row) for row in points)
        totals = sum(row["metrics"]["qualified_tokens"] for row in valid)
        duration = sum(row["metrics"]["duration_s"] for row in valid)
        goodput = totals / duration if duration else None
        hourly = points[0]["hourly_rate"] if points else None
        attained = [row["metrics"]["joint_attainment"] for row in valid]
        status = ("confirmed" if confirmed else "valid_negative"
                  if any(row.get("dispatch", {}).get("passed", True) is True
                         and (row["metrics"]["joint_attainment"] < STUDY["attainment"]
                              or row["queue"]["growth"] is True) for row in valid)
                  else "insufficient_valid_repetitions")
        summary.append({
            "gpu": gpu, "phase": phase, "config": config, "rate": rate, "status": status,
            "seeds": seeds, "valid_repetitions": len(valid), "expected_repetitions": len(SEEDS),
            "hourly_rate": hourly, "qualified_tokens": totals, "benchmark_seconds": duration,
            "pooled_token_goodput": goodput, "mean_attainment": mean(attained) if attained else None,
            "sample_sd_attainment": stdev(attained) if len(attained) > 1 else None,
            "pooled_cost_per_million": cost(hourly, goodput) if confirmed else None,
        })
    return summary


def comparison(summary, plans, same_platform_stack):
    choices = {"A_common": {}, "A_highest_confirmed": {}, "B_selected_tuning": {}}
    for gpu, plan in plans.items():
        confirmed = [row for row in summary if row["gpu"] == gpu and row["status"] == "confirmed"]
        baseline = [row for row in confirmed if row["config"] == "C0"]
        chosen = plan["roles"].get("tuned")
        sets = {
            "A_common": [row for row in baseline if row["rate"] == STUDY["common_rates"][0]],
            "A_highest_confirmed": baseline,
            "B_selected_tuning": [row for row in confirmed if chosen and row["config"] == chosen["config"]],
        }
        for arm, rows in sets.items():
            choices[arm][gpu] = max(rows, key=lambda row: (row["rate"], row["pooled_token_goodput"]),
                                    default=None)
    result = {"reference_break_even": STUDY["gpu"]["h100"]["reference_rate"]
              / STUDY["gpu"]["a100"]["reference_rate"]}
    comparable_search = all(plan.get("tuning_complete", False) for plan in plans.values())
    for arm, choices_by_gpu in choices.items():
        entry = {"points": choices_by_gpu, "status": "unresolved"}
        a100, h100 = (choices_by_gpu.get(gpu) for gpu in ("a100", "h100"))
        if a100 and h100 and same_platform_stack:
            ratio = h100["pooled_token_goodput"] / a100["pooled_token_goodput"]
            threshold = h100["hourly_rate"] / a100["hourly_rate"]
            observed = ("h100_lower_cost" if ratio > threshold else
                        "a100_lower_cost" if ratio < threshold else "equal_cost")
            entry |= {"observed_cost_order": observed, "qualified_goodput_ratio": ratio,
                      "actual_break_even_ratio": threshold}
            if arm != "B_selected_tuning" or comparable_search:
                entry["status"] = observed
            else:
                entry["reason"] = "incomplete_comparable_search"
        result[arm] = entry
    return result


def stack_matches(sessions, roots):
    if set(sessions) != {"a100", "h100"}:
        return False
    a100, h100 = (sessions[gpu] for gpu in ("a100", "h100"))
    for key in ("commit", "provider_image"):
        if a100[key] != h100[key]:
            return False
    runtimes = [root / "gpu.json" for root in roots]
    if not all(path.is_file() for path in runtimes):
        return False
    runtime_a, runtime_h = map(read_json, runtimes)
    for key in ("python", "cuda", "bench_source_sha256"):
        if runtime_a.get(key) is not None and runtime_h.get(key) is not None and runtime_a[key] != runtime_h[key]:
            return False
    for name, value in runtime_a.get("packages", {}).items():
        other = runtime_h.get("packages", {}).get(name)
        if value is not None and other is not None and value != other:
            return False
    snapshots = [root / "snapshot.json" for root in roots]
    if not all(path.is_file() for path in snapshots):
        return False
    model_a, model_h = map(read_json, snapshots)
    return all(model_a[key] == model_h[key] for key in ("model", "revision", "sha256"))


def save_csv(path, rows, columns):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def figures(output, rows, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for gpu, color in (("a100", "#2563a6"), ("h100", "#a13045")):
        matched = [row for row in rows if row["gpu"] == gpu and row["config"] == "C0"
                   and row["phase"] in ("screen", "formal", "fallback") and row["metrics"]]
        for phase, marker in (("screen", "x"), ("formal", "o"), ("fallback", "s")):
            points = [row for row in matched if row["phase"] == phase and row["measurement_valid"]]
            if points:
                axes[0].scatter([row["rate"] for row in points],
                                [100 * row["metrics"]["joint_attainment"] for row in points],
                                color=color, marker=marker, label=f"{gpu.upper()} {phase}")
        qualified = [row for row in summary if row["gpu"] == gpu and row["status"] == "confirmed"]
        for row in qualified:
            axes[1].scatter(row["rate"], row["pooled_cost_per_million"], color=color)
            offset = 6 if gpu == "a100" else -8
            axes[1].annotate(f'{gpu.upper()} {row["config"]}',
                             (row["rate"], row["pooled_cost_per_million"]),
                             xytext=(5, offset), textcoords="offset points", fontsize=8)
    axes[0].axhline(100 * STUDY["attainment"], color="#444444", linestyle="--", linewidth=1)
    axes[0].set(title="Common configuration", xlabel="Offered requests/s", ylabel="Joint attainment (%)")
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(fontsize=8)
    axes[1].set(title="Confirmed formal points", xlabel="Offered requests/s",
                ylabel="GPU rental USD per million qualifying output tokens")
    if not any(row["status"] == "confirmed" for row in summary):
        axes[1].text(.5, .5, "No confirmed points", ha="center", transform=axes[1].transAxes)
    for axis in axes:
        axis.grid(alpha=.2)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"article3-slo-economics.{suffix}", dpi=180)
    plt.close(fig)


def analyze(roots, output, receipts=(), make_figures=True):
    output.mkdir(parents=True, exist_ok=False)
    sessions, plans, searches, rows = {}, {}, {}, []
    for root in roots:
        session = read_json(root / "session.json")
        gpu = session["gpu"]
        if gpu in sessions:
            raise ValueError(f"duplicate architecture evidence: {gpu}")
        sessions[gpu] = session
        plan = root / "formal-plan.json"
        if plan.is_file():
            plans[gpu] = read_json(plan)
        progress = root / "search-progress.json"
        searches[gpu] = read_json(progress) if progress.is_file() else plans.get(gpu, {}).get("search", {})
        current = list(point_rows(root, session))
        if plan.is_file():
            frozen = plans[gpu]
            cells = {(item["config"], item["rate"]) for item in frozen["cells"]}
            alternate = frozen.get("fallback")
            for row in current:
                key = (row["config"], row["rate"])
                phase = row["phase"]
                if phase not in ("formal", "fallback"):
                    continue
                if phase == "fallback":
                    key_ok = alternate is not None and key == (
                        alternate["cell"]["config"], alternate["cell"]["rate"],
                    )
                else:
                    key_ok = key in cells
                if (not key_ok or row["seed"] not in SEEDS
                        or row["count"] != Cell(*key).prompts or frozen["seeds"] != list(SEEDS)):
                    row["measurement_valid"] = False
                    row["error"] = "point deviates from frozen protocol"
        else:
            for row in current:
                if row["phase"] in ("formal", "fallback"):
                    row["measurement_valid"] = False
                    row["error"] = "formal plan missing"
        rows.extend(current)
    conflicts = match_workloads(rows)
    for conflict in conflicts:
        if conflict["kind"] == "screen":
            for gpu, _, _ in conflict["points"]:
                if gpu in plans:
                    plans[gpu]["tuning_complete"] = False
    for row in rows:
        if not row["measurement_valid"]:
            row["measurement_status"] = "invalid_measurement"
        elif row.get("dispatch", {}).get("passed", True) is None:
            row["measurement_status"] = "unobservable"
        elif row["metrics"]["joint_attainment"] < STUDY["attainment"]:
            row["measurement_status"] = "valid_slo_failure"
        elif row["queue"]["growth"]:
            row["measurement_status"] = "valid_backlog_growth"
        elif not qualifies(row):
            row["measurement_status"] = "unobservable"
        else:
            row["measurement_status"] = "pass"
    summary = aggregate(rows, plans)
    matched_stack = stack_matches(sessions, roots)
    report = {
        "platform_stack_matches": matched_stack, "workload_conflicts": conflicts,
        "comparison": comparison(summary, plans, matched_stack), "formal_cells": summary,
        "capacity_brackets": {
            gpu: {cfg: boundary | {
                "unresolved": boundary["pass"] is None or boundary["fail"] is None
                or boundary["nonmonotone"],
            } for cfg, boundary in plan["bracket"].items()} for gpu, plan in plans.items()
        },
        "campaign_estimated_compute_usd": (
            sum(row["estimated_compute_usd"] for row in receipts) if receipts else None
        ),
        "campaign_receipts": list(receipts), "sessions": sessions,
        "search": searches,
        "scheduler_configs": {gpu: plan.get("configs", {}) for gpu, plan in plans.items()},
        "tuning_complete": {gpu: plan.get("tuning_complete", False) for gpu, plan in plans.items()},
    }
    write_json(output / "report.json", report)
    write_json(output / "repetitions.json", rows)
    repetitions = []
    for row in rows:
        metrics = row["metrics"]
        repetitions.append({
            **row, **metrics, **row.get("observability", {}), **row.get("dispatch", {}),
            "queue_growth": row["queue"]["growth"],
            "qualifies": bool(metrics) and qualifies(row) and row["phase"] in ("formal", "fallback"),
        })
    save_csv(output / "repetitions.csv", repetitions, (
        "gpu", "phase", "config", "rate", "seed", "count", "measurement_valid", "measurement_status",
        "qualifies", "queue_growth", "error", "submitted_denominator", "recorded", "missing",
        "completed", "failed", "duration_s", "joint_attainment", "ttft_attainment", "tpot_attainment",
        "ttft_p95_ms", "tpot_p95_ms", "request_throughput", "output_token_throughput",
        "request_goodput", "qualified_tokens", "token_goodput", "hourly_rate", "cost_per_million",
        "nominal_send_s", "realized_send_s", "realized_rps", "lag_p99_ms", "lag_max_ms",
        "client_queue_p99_ms", "running_mean", "waiting_mean", "kv_cache_max", "preemptions",
        "queue_mean_ms", "prefill_mean_ms", "decode_mean_ms",
    ))
    if make_figures:
        figures(output, rows, summary)
    return report


def main():
    parser = argparse.ArgumentParser(description="Analyze Article #3 evidence or verify Article #2 goodput")
    sub = parser.add_subparsers(dest="action", required=True)
    campaign = sub.add_parser("campaign")
    campaign.add_argument("runs", type=Path, nargs="+")
    campaign.add_argument("--output", type=Path, required=True)
    campaign.add_argument("--receipt", type=Path, action="append", default=[])
    campaign.add_argument("--no-figures", action="store_true")
    historical = sub.add_parser("historical")
    historical.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "historical":
        rows = [row for archive in args.archives for row in historic(archive)]
        verified = sum(row["goodput_verified"] for row in rows)
        print(f"{verified}/{len(rows)} Article #2 points verified")
        if not rows or verified != len(rows):
            raise SystemExit(1)
    else:
        analyze(args.runs, args.output, [read_json(path) for path in args.receipt],
                make_figures=not args.no_figures)


if __name__ == "__main__":
    main()
