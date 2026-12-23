import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
import json


STUDY = json.loads(Path(__file__).with_name("study.json").read_text())
SEEDS = tuple(STUDY["formal_seeds"])
BASE_ALTERNATIVES = ("C1", "C2")
CANDIDATES = (*STUDY["configs"], "C4")


@dataclass(frozen=True)
class Screen:
    config: str
    rate: int
    attainment: float
    token_goodput: float
    valid: bool = True
    backlog_growth: bool | None = False
    fingerprints: dict = field(default_factory=dict)
    pressure: dict = field(default_factory=dict)
    ttft_pressure: bool = False
    dispatch_observed: bool = True

    @property
    def status(self):
        if not self.valid:
            return "invalid_measurement"
        if not self.dispatch_observed:
            return "unobservable"
        if self.attainment < STUDY["attainment"]:
            return "valid_slo_failure"
        if self.backlog_growth is None:
            return "unobservable"
        if self.backlog_growth:
            return "valid_backlog_growth"
        return "pass"

    @property
    def passes(self):
        return self.status == "pass"


@dataclass(frozen=True)
class Cell:
    config: str
    rate: int

    @property
    def prompts(self):
        return max(STUDY["formal_min_requests"],
                   math.ceil(STUDY["formal_min_send_seconds"] * self.rate))

    @property
    def screen_prompts(self):
        return max(STUDY["screen_requests"], math.ceil(STUDY["screen_min_send_seconds"] * self.rate))

    @property
    def label(self):
        return f"{self.config}-r{self.rate}"


def valid_points(rows):
    return [row for row in rows if row.status not in ("invalid_measurement", "unobservable")]


def bracket(rows, budget_limited=False):
    """Only valid exploratory observations supply pass/fail endpoints."""
    eligible = valid_points(rows)
    passing = [row.rate for row in eligible if row.passes]
    failing = [row.rate for row in eligible if not row.passes]
    lower = max(passing, default=None)
    upper = min((rate for rate in failing if lower is None or rate > lower), default=None)
    inconsistent = lower is not None and any(rate <= lower for rate in failing)
    open_boundary = lower is None or upper is None or inconsistent
    width = upper - lower if lower is not None and upper is not None else None
    tolerance = max(2, .10 * lower) if lower is not None else None
    return {
        "pass": lower, "fail": upper, "nonmonotone": inconsistent,
        "status": "open" if open_boundary else "resolved",
        "budget_limited": budget_limited, "width_rps": width,
        "needs_refinement": width is not None and width > tolerance,
        "invalid_rates": sorted({row.rate for row in rows if row.status == "invalid_measurement"}),
        "unobservable_rates": sorted({row.rate for row in rows if row.status == "unobservable"}),
    }


def next_probe(rows, *, extra=False):
    limits = bracket(rows)
    passed, failed = limits["pass"], limits["fail"]
    seen = {row.rate for row in rows}
    minimum, maximum = STUDY["screen_rate_bounds"]
    if extra:
        maximum = STUDY["expansion_rate_ceiling"]
    if limits["nonmonotone"]:
        return None
    if passed is not None and failed is not None:
        tolerance = max(2, .10 * passed) if extra else 2
        if failed - passed <= tolerance:
            return None
        remaining = set(range(passed + 1, failed)) - seen
        return min(remaining, key=lambda r: (abs(r - (passed + failed) / 2), r), default=None)
    if passed is not None:
        rate = min(maximum, math.ceil(passed * 1.25) if extra else passed * 3 // 2)
    elif failed is not None and not extra:
        rate = max(minimum, (failed * 2 + 1) // 3)
    else:
        return None
    return rate if rate not in seen else None


def tuning_rates(rows):
    eligible = valid_points(rows)
    limits = bracket(eligible)
    passed, failed = limits["pass"], limits["fail"]
    observed = sorted({row.rate for row in eligible})
    if passed is not None and failed is not None:
        return [passed, failed]
    return observed[-2:] if passed is not None else observed[:2]


def choose(rows, *, provisional=False):
    passing = [row for row in rows if row.passes]
    if provisional and not passing:
        # A missing queue observation can still nominate a point for formal
        # measurement. Capacity confirmation requires observable queue evidence.
        passing = [row for row in rows if row.valid and row.backlog_growth is None
                   and row.attainment >= STUDY["attainment"]]
    return max(passing, key=lambda row: (
        row.attainment >= STUDY["screen_preferred_attainment"], row.token_goodput,
        row.attainment, row.rate, -CANDIDATES.index(row.config),
    ), default=None)


def expansion_decision(candidate, rows):
    if candidate == "C3":
        parent = "C2"
        key = "sequence"
    else:
        best = choose([row for row in rows if row.config in ("C0", "C2", "C3")])
        if best is None:
            return {"status": "unobservable", "reason": "no_passing_8192_parent"}
        parent = best.config
        key = "token"
    parent_rows = [row for row in rows if row.config == parent]
    rates = tuning_rates(parent_rows)
    decision = {"parent": parent, "rates": rates}
    edge = [row for row in parent_rows if row.rate in rates and row.status not in ("invalid_measurement", "unobservable")]
    stats = [row.pressure.get(key) for row in edge]
    if len(rates) < 2:
        return decision | {"status": "unobservable", "reason": "fewer_than_two_valid_parent_rates"}
    if candidate == "C3":
        upper = next(row for row in edge if row.rate == max(rates))
        matches = [row for row in valid_points(rows) if row.config == "C0"
                   and row.rate == upper.rate and row.fingerprints and row.fingerprints == upper.fingerprints]
        if upper.passes and any(not row.passes or (
            row.token_goodput > 0 and upper.token_goodput >= row.token_goodput * (
                1 + STUDY["expansion_goodput_gain"]
            )
        ) for row in matches):
            return decision | {"status": "triggered", "reason": "matched_c2_improvement"}
    if any(row.pressure.get(key) is True and (candidate == "C3" or row.ttft_pressure)
           for row in edge):
        return decision | {"status": "triggered", "reason": f"{key}_pressure"}
    if any(value is None for value in stats):
        return decision | {"status": "unobservable", "reason": f"missing_aligned_{key}_evidence"}
    return decision | {"status": "screened_out", "reason": f"no_{key}_trigger"}


def formal_plan(rows, search=None):
    common_rows = [row for row in rows if row.config == "C0"]
    base = choose(common_rows, provisional=True)
    best = choose(rows, provisional=True)
    roles = {"common": Cell("C0", STUDY["common_rates"][0])}
    if base:
        roles["controlled"] = Cell(base.config, base.rate)
    if best:
        roles["tuned"] = Cell(best.config, best.rate)
    cells = list(dict.fromkeys(roles.values()))
    # A single fallback per GPU. Prioritize B, then A, then the common anchor.
    fallback = None
    for role in ("tuned", "controlled", "common"):
        if role not in roles:
            continue
        target = roles[role]
        lower = choose([row for row in rows if row.config == target.config and row.rate < target.rate
                        and Cell(row.config, row.rate) not in cells])
        if lower:
            fallback = {"target": asdict(target), "cell": asdict(Cell(lower.config, lower.rate))}
            break
    search = search or {}
    candidates_complete = all(
        len({row.rate for row in valid_points(rows) if row.config == config}) >= 2
        for config in BASE_ALTERNATIVES
    )
    expansion_complete = all(
        decision["status"] in ("tested", "screened_out")
        for decision in search.get("expansion", {}).values()
    )
    complete = candidates_complete and expansion_complete and not search.get("budget_limited")
    return {
        "roles": {role: asdict(cell) for role, cell in roles.items()},
        "cells": [asdict(cell) for cell in cells],
        "fallback": fallback,
        "tuning_complete": complete,
        "seeds": list(SEEDS),
        "search": search,
        "bracket": {cfg: bracket([row for row in rows if row.config == cfg],
                                 cfg in search.get("budget_limited", ())) for cfg in CANDIDATES},
    }


def formal_order(cells, seed_index):
    """Rotate rates, preserve one warm server per config per repetition."""
    cells = sorted(cells, key=lambda cell: (cell.config, cell.rate))
    groups = list(dict.fromkeys(cell.config for cell in cells))
    if seed_index % 2:
        groups.reverse()
    ordered = []
    for config in groups:
        rates = [cell for cell in cells if cell.config == config]
        offset = seed_index % len(rates)
        ordered.append(rates[offset:] + rates[:offset])
    return ordered
