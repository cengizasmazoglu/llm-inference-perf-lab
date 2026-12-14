import math
from dataclasses import asdict, dataclass
from pathlib import Path
import json


STUDY = json.loads(Path(__file__).with_name("study.json").read_text())
SEEDS = tuple(STUDY["formal_seeds"])
CANDIDATES = tuple(STUDY["configs"])


@dataclass(frozen=True)
class Screen:
    config: str
    rate: int
    attainment: float
    token_goodput: float
    valid: bool = True
    backlog_growth: bool | None = False

    @property
    def passes(self):
        return (self.valid and self.backlog_growth is False
                and self.attainment >= STUDY["attainment"])


@dataclass(frozen=True)
class Cell:
    config: str
    rate: int

    @property
    def prompts(self):
        return max(STUDY["formal_min_requests"],
                   math.ceil(STUDY["formal_min_send_seconds"] * self.rate))

    @property
    def label(self):
        return f"{self.config}-r{self.rate}"


def bracket(rows):
    """Only delivered, observable points bound the exploratory pass region."""
    eligible = [row for row in rows if row.valid and row.backlog_growth is not None]
    passing = [row.rate for row in eligible if row.passes]
    failing = [row.rate for row in eligible if not row.passes]
    lower = max(passing, default=None)
    upper = min((rate for rate in failing if lower is None or rate > lower), default=None)
    inconsistent = lower is not None and any(rate < lower for rate in failing)
    return {"pass": lower, "fail": upper, "nonmonotone": inconsistent}


def next_probe(rows):
    limits = bracket(rows)
    passed, failed = limits["pass"], limits["fail"]
    seen = {row.rate for row in rows}
    minimum, maximum = STUDY["screen_rate_bounds"]
    if passed is not None and failed is not None:
        if failed - passed <= 2:
            return None
        remaining = set(range(passed + 1, failed)) - seen
        return min(remaining, key=lambda r: (abs(r - (passed + failed) / 2), r), default=None)
    if passed is not None:
        rate = min(maximum, max(seen) * 3 // 2)
    elif failed is not None:
        rate = max(minimum, (min(seen) * 2 + 1) // 3)
    else:
        return None
    return rate if rate not in seen else None


def tuning_rates(rows):
    limits = bracket(rows)
    passed, failed = limits["pass"], limits["fail"]
    observed = sorted({row.rate for row in rows})
    if passed is not None and failed is not None:
        return [passed, failed]
    if passed is None:
        return observed[:2]
    return sorted(observed, key=lambda rate: (abs(rate - passed), rate))[:2]


def choose(rows):
    passing = [row for row in rows if row.passes]
    if not passing:
        return None
    return max(passing, key=lambda row: (
        row.attainment >= STUDY["screen_preferred_attainment"], row.token_goodput,
        row.attainment, row.rate, -CANDIDATES.index(row.config),
    ))


def formal_plan(rows):
    common_rows = [row for row in rows if row.config == "C0"]
    base = choose(common_rows)
    best = choose(rows)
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
    return {
        "roles": {role: asdict(cell) for role, cell in roles.items()},
        "cells": [asdict(cell) for cell in cells],
        "fallback": fallback,
        "tuning_complete": all(
            len({row.rate for row in rows if row.config == config
                 and row.valid and row.backlog_growth is not None}) >= 2
            for config in CANDIDATES[1:]
        ),
        "seeds": list(SEEDS),
        "bracket": {cfg: bracket([row for row in rows if row.config == cfg]) for cfg in CANDIDATES},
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
