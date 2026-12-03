#!/usr/bin/env python3
"""Replay one LiveCodeBench problem at two sampling settings to see whether a runaway is a sampling effect.

Use it when a model hits the token cap with no code on a problem. It sends the same prompt the leg
sends, once greedy and once at the model's recommended sampling, and prints whether each finished
and how many tokens it spent. A model that loops at both settings has a model problem, not a
sampling problem. It sends two requests of up to --max-tokens each, so run it with the server idle.

    python3 scripts/tools/probe_lcb_problem.py --src LCB_CHECKOUT --partial PARTIAL.jsonl \\
        --question-id 3674 --model NAME [--endpoint http://127.0.0.1:8000/v1] [--max-tokens 40000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.adapters.lcb import Helpers, load_helpers  # noqa: E402

REQUEST_TIMEOUT_S = 900
SAMPLING_SETTINGS = (
    ("temp0.0", {"temperature": 0.0}),
    ("temp0.7_k20_p0.95", {"temperature": 0.7, "top_p": 0.95, "top_k": 20}),
)


def find_problem(partial_path: str, question_id: str) -> dict:
    """Return the problem record with this question id from a partial or problems jsonl."""
    with open(partial_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if str(record["question_id"]) == question_id:
                return record
    raise SystemExit(f"question id {question_id} is not in {partial_path}")


def ask_once(endpoint: str, model: str, messages: list[dict], max_tokens: int, sampling: dict) -> dict:
    """Send one chat completion and return the decoded response."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, **sampling}
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return json.load(response)


def report(name: str, reply: dict, helpers: Helpers, seconds: float) -> None:
    """Print how one reply ended."""
    choice = reply["choices"][0]
    code = helpers.extract_code(choice["message"].get("content") or "")
    print(f"{name} finish {choice['finish_reason']} tokens {reply['usage']['completion_tokens']} "
          f"code_chars {len(code)} secs {seconds:.0f}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Replay one LiveCodeBench problem greedy and at recommended sampling.")
    parser.add_argument("--src", required=True, help="LiveCodeBench checkout (the leg's --src)")
    parser.add_argument("--partial", required=True, help="jsonl holding the problem record")
    parser.add_argument("--question-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--max-tokens", type=int, default=40000)
    args = parser.parse_args(argv)

    helpers = load_helpers(args.src)
    messages = helpers.format_prompt(find_problem(args.partial, args.question_id))
    for name, sampling in SAMPLING_SETTINGS:
        started = time.time()
        reply = ask_once(args.endpoint, args.model, messages, args.max_tokens, sampling)
        report(name, reply, helpers, time.time() - started)


if __name__ == "__main__":
    main()
