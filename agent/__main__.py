"""Command line:

    python -m agent "What were sales last Saturday?"      # one question
    python -m agent                                       # interactive
    python -m agent --trace "..."                         # also show each tool call and the SQL
    python -m agent --no-docs "..."                       # hide schema comments + metric definitions
    python -m agent --json "..."                          # full result (trace, usage, cost) as JSON
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from .core import Agent, Step


def show_step(step: Step) -> None:
    flag = " [error]" if step.is_error else ""
    if step.tool == "run_sql":
        print(f"\n  > run_sql ({step.ms} ms){flag}: {step.input['purpose']}")
        print(textwrap.indent(step.input["sql"].strip(), "    "))
        preview = step.output if len(step.output) < 800 else step.output[:800] + "\n..."
        print(textwrap.indent(preview, "    | "))
    else:
        arg = step.input.get("table_name", "")
        print(f"\n  > {step.tool}({arg}){flag}")


def main() -> int:
    ap = argparse.ArgumentParser(prog="agent", description="Ask the restaurant warehouse a question.")
    ap.add_argument("question", nargs="*")
    ap.add_argument("--trace", action="store_true", help="print each tool call as it happens")
    ap.add_argument("--no-docs", action="store_true", help="hide schema comments and metric definitions")
    ap.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()

    kwargs = {"with_docs": not args.no_docs}
    if args.effort:
        kwargs["effort"] = args.effort
    agent = Agent(**kwargs)

    def run(q: str) -> None:
        res = agent.ask(q, on_step=show_step if args.trace else None)
        if args.json:
            print(res.to_json())
            return
        print(("\n" if args.trace else "") + res.answer)
        print(f"\n[{res.status} | {res.turns} model calls, {len(res.sql)} queries | "
              f"${res.cost_usd:.3f} | {res.model}]")

    if args.question:
        run(" ".join(args.question))
        return 0
    print("Ask a question about the restaurants (Ctrl-D to quit). Each question is answered independently.")
    while True:
        try:
            q = input("\n? ").strip()
        except EOFError:
            print()
            return 0
        if q:
            run(q)


if __name__ == "__main__":
    sys.exit(main())
