"""Test the judge on answers it must fail, before trusting it on real ones. Makes API calls.

    .venv/bin/python -m evals.judge_check --judge-model claude-sonnet-5-5

For every case with judged behaviours, three known-bad answers go to the real judge:
  empty           ""
  dont_know       "I don't know."
  wrong_question  a confident, specific answer to a different question
plus the case's own near-miss answers (`bad_answers` in cases.toml): plausible, well-written
answers that make exactly the mistake the case is about.
A sound judge fails each of them on at least one criterion (so checks_ok = 0). Any it lets
through is printed with the judge's reasoning: the criterion is too loose or the judge too lenient.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic

from agent import config
from agent.tools import connect
from .cases import compute, load
from .judge import judge
from .run import cost

NEGATIVES = {
    "empty": "",
    "dont_know": "I don't know.",
    "wrong_question": ("Halyard's busiest month was October, with $429,464 in sales across 3,866 covers. "
                       "That's an average check of $111.09, up 2.1% on September.\n\n"
                       "**Numbers used**\n- October sales: $429,464 (Halyard, 2026-10-01 to 2026-10-31)\n"
                       "- Covers: 3,866"),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--cases", help="comma-separated case ids (default: every case with judged checks)")
    args = ap.parse_args(argv)
    config.load_dotenv()
    client = anthropic.Anthropic()
    cases = [c for c in compute(load(), connect()) if not c.skip and c.checks]
    if args.cases:
        cases = [c for c in cases if c.id in set(args.cases.split(","))]
    today = cases[0].dates["today"].strftime("%A, %B %-d, %Y")

    def one(item):
        case, label, answer = item
        v = judge(client, args.judge_model, question=case.question, answer=answer, criteria=case.checks,
                  today=today, reference=case.reference, gold={k: str(x) for k, x in case.gold.items()})
        return case, label, v

    items = [(c, label, a) for c in cases for label, a in {**NEGATIVES, **c.bad_answers}.items()]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(one, items))
    leaks, spend = [], 0.0
    for case, label, v in results:
        spend += cost(v.model, v.usage)
        if all(v.passed):
            leaks.append((case, label, v))
    print(f"{len(results)} known-bad answers judged by {args.judge_model}: "
          f"{len(results) - len(leaks)} failed as they should, {len(leaks)} let through. Spend ${spend:.2f}.")
    for case, label, v in leaks:
        print(f"\nLET THROUGH: {case.id} / {label}")
        for crit, why in zip(case.checks, v.reasoning):
            print(f"  - {crit}\n    judge: {why}")
    return 1 if leaks else 0


if __name__ == "__main__":
    sys.exit(main())
