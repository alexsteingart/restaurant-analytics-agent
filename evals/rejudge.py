"""Re-grade a finished run's answers with a second judge and report where the two judges disagree.
Makes API calls (judge only; the agent is not re-run).

    .venv/bin/python -m evals.rejudge --variant baseline --judge-model claude-sonnet-5-5

Use it to choose the judge: if a cheaper judge agrees with a stronger one on real answers
(not just the obviously bad ones in judge_check), the cheaper one is good enough. Every
disagreement is printed with both judges' reasoning so a person can say which was right.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import anthropic

from agent import config
from agent.tools import connect
from .cases import compute, load
from .judge import judge
from .run import FLOW, cost


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", type=Path, default=FLOW)
    ap.add_argument("--variant", default="baseline")
    ap.add_argument("--judge-model", required=True, help="the second judge")
    ap.add_argument("--cases", help="comma-separated case ids (default: every judged case in the run)")
    args = ap.parse_args(argv)
    config.load_dotenv()

    by_id = {c.id: c for c in compute(load(), connect()) if not c.skip}
    rows = [json.loads(line) for line in (args.flow / args.variant / "results.jsonl").read_text().splitlines()
            if line.strip()]
    rows = [r for r in rows if r.get("meta", {}).get("checks") and r["prompt_id"] in by_id]
    if args.cases:
        rows = [r for r in rows if r["prompt_id"] in set(args.cases.split(","))]
    if not rows:
        print("no judged rows to re-grade", file=sys.stderr)
        return 2
    first_judge = rows[0].get("judge_model")
    if args.judge_model == first_judge:
        print(f"the run was already judged by {first_judge}; pick a different model", file=sys.stderr)
        return 2
    today = next(iter(by_id.values())).dates["today"].strftime("%A, %B %-d, %Y")
    client = anthropic.Anthropic()

    def one(r):
        c = by_id[r["prompt_id"]]
        v = judge(client, args.judge_model, question=c.question, answer=r["answer"], criteria=c.checks, today=today,
                  reference=c.reference, gold={k: str(x) for k, x in c.gold.items()})
        return r, v

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(one, rows))

    n = agree = 0
    spend = 0.0
    diffs = []
    for r, v in results:
        spend += cost(v.model, v.usage)
        for old, new_pass, new_why in zip(r["meta"]["checks"], v.passed, v.reasoning):
            n += 1
            if old["pass"] == new_pass:
                agree += 1
            else:
                diffs.append((r, old, new_pass, new_why))
    case_level = sum(all(o["pass"] for o in r["meta"]["checks"]) == all(v.passed) for r, v in results)
    print(f"{first_judge} vs {args.judge_model} on {len(results)} answers / {n} criteria: "
          f"criteria agree {agree}/{n} ({100 * agree / n:.0f}%), case verdicts agree {case_level}/{len(results)}. "
          f"Spend ${spend:.2f}.")
    for r, old, new_pass, new_why in diffs:
        print(f"\n--- {r['prompt_id']} rep {r['rep']}\n  criterion: {old['criterion']}")
        print(f"  {first_judge}: {'PASS' if old['pass'] else 'FAIL'} -- {old['reasoning']}")
        print(f"  {args.judge_model}: {'PASS' if new_pass else 'FAIL'} -- {new_why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
