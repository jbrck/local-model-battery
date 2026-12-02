#!/usr/bin/env python3
"""Regrade a finished MATH-500 run from its saved outputs with the current grader. Read-only on the run.

Use it before comparing a run graded under an older grader with a run graded under this one.
Writes a per-case csv and a summary json, and prints the summary.

    python3 scripts/tools/regrade_math500.py RUN_DIR [--items data/math500.json] [--out DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.bench_math500 import _grade_answer, _grade_strict  # noqa: E402
from scripts.lib.math_answer import final_span, tolerant_grade  # noqa: E402

CASES_SUBDIR = Path("legs/cases/math500")
DEFAULT_ITEMS = "data/math500.json"
CSV_NAME = "math500-regrade-cases.csv"
SUMMARY_NAME = "math500-regrade-summary.json"
# A reply with no content that stopped on the length limit never reached an answer.
KIND_ANSWERED = "answered"
KIND_CAP_HIT = "cap_hit_empty"
KIND_EMPTY = "empty"
KIND_REPETITION = "repetition_stop"
# Maya's loop guard ends a repeating answer with this sentence.
REPETITION_MARK = "kept repeating itself"
SPAN_COLUMN_WIDTH = 80


def classify(content: str, finish_reason: str) -> str:
    """Why a reply is or is not gradable."""
    if not content.strip():
        return KIND_CAP_HIT if finish_reason == "length" else KIND_EMPTY
    if REPETITION_MARK in content:
        return KIND_REPETITION
    return KIND_ANSWERED


def regrade_case(path: Path, items: list[dict]) -> dict:
    """One saved case graded three ways: as written, strict reader, current grader."""
    record = json.loads(path.read_text())
    index = int(record["case"])
    gold = items[index]["answer"]
    payload = record["payload"]
    choice = payload["choices"][0]
    content = (choice.get("message") or {}).get("content") or ""
    finish_reason = str(choice.get("finish_reason") or "")
    kind = classify(content, finish_reason)
    answered = kind == KIND_ANSWERED
    strict = answered and _grade_strict(gold, content)
    tier = tolerant_grade(gold, content) if answered and not strict else ""
    return {
        "case": index,
        "kind": kind,
        "gold": gold,
        "span": (final_span(content) or "")[:SPAN_COLUMN_WIDTH],
        "tokens": payload["usage"]["completion_tokens"],
        "finish_reason": finish_reason,
        "as_written": int(bool(record.get("correct"))),
        "strict": int(strict),
        "current": int(answered and _grade_answer(gold, content)),
        "rescued_by": "strict" if strict else tier,
    }


def summarize(rows: list[dict]) -> dict:
    """Counts per grader and per rescue tier."""
    total = len(rows)
    answered = sum(row["kind"] == KIND_ANSWERED for row in rows)
    summary: dict = {
        "cases": total,
        "answered": answered,
        "non_answers": {kind: sum(row["kind"] == kind for row in rows)
                        for kind in (KIND_CAP_HIT, KIND_EMPTY, KIND_REPETITION)},
    }
    for grader in ("as_written", "strict", "current"):
        correct = sum(row[grader] for row in rows)
        summary[grader] = {"correct": correct,
                           "pct_of_cases": round(100 * correct / total, 1),
                           "pct_of_answered": round(100 * correct / answered, 1) if answered else 0.0}
    summary["current_rescued_by"] = {
        tier: sum(row["rescued_by"] == tier for row in rows)
        for tier in ("strict", "last-line", "answer-first")}
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regrade a finished MATH-500 run from its saved outputs.")
    parser.add_argument("run", type=Path, help="finished battery run directory")
    parser.add_argument("--items", type=Path, default=Path(DEFAULT_ITEMS))
    parser.add_argument("--out", type=Path, default=None,
                        help="where to write the csv and json (default: RUN/legs)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    items = json.loads(args.items.read_text())
    paths = sorted((args.run / CASES_SUBDIR).glob("*.json"))
    if not paths:
        raise SystemExit(f"no math500 cases under {args.run / CASES_SUBDIR}")
    rows = [regrade_case(path, items) for path in paths]
    out = args.out or (args.run / "legs")
    out.mkdir(parents=True, exist_ok=True)
    with (out / CSV_NAME).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (out / SUMMARY_NAME).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
