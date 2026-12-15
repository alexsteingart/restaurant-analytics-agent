"""Test the eval itself, with no API calls: does the runner + grader score what it should?

    .venv/bin/python -m evals.selftest

Pushes stand-in answers through the real runner (evals.run.execute) and grader into a
scratch directory, and checks:
  oracle   an answer stating every gold value               -> numbers pass on every case
  null     an empty answer / "I don't know"                  -> numbers fail on every case that has them
  trap     an answer stating the wrong-way (trap) values     -> numbers fail on every trap case
  errors   API error, wrong served model, wall-clock timeout -> land in errors.jsonl, not scored as 0
  resume   running the oracle again                          -> nothing re-runs
The judge is stubbed here (pass-all for the oracle, fail-all for null) because these tests are
about plumbing; the real judge's own negative tests need API calls and live in evals/judge_check.py.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import anthropic
import httpx2

from agent import config
from agent.core import Result
from agent.tools import connect
from .cases import compute, load
from .run import execute, oracle_answer
from .judge import Verdict

MODEL = config.MODEL


def fake_run(case, answer, served=MODEL):
    return Result(question=case.question, answer=answer, status="answered", model=served,
                  served_models=[served], transcript=[{"role": "user", "content": case.question},
                                                      {"role": "assistant", "content": answer}])


def stub_judge(verdict: bool):
    return lambda case, answer: Verdict(passed=[verdict] * len(case.checks), reasoning=["stub"] * len(case.checks),
                                        model="stub", usage={})


def rows(vdir: Path, name="results.jsonl"):
    p = vdir / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def main() -> int:
    cases = [c for c in compute(load(), connect()) if not c.skip]
    trap_cases = [c for c in cases if c.trap]
    failures = []

    def expect(cond, msg):
        print(("  ok   " if cond else "  FAIL ") + msg)
        if not cond:
            failures.append(msg)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        print("oracle: every gold value stated")
        ctx = {"model": MODEL, "timeout_s": 30, "app_fn": lambda c: fake_run(c, oracle_answer(c)),
               "judge_fn": stub_judge(True)}
        execute(cases, tmp / "oracle", ctx, reps=1, concurrency=8)
        r = rows(tmp / "oracle")
        expect(len(r) == len(cases), f"{len(r)}/{len(cases)} rows written")
        bad = [x["prompt_id"] for x in r if not x["grade"]["values_ok"]]
        expect(not bad, f"numbers pass on every case (failing: {bad})")
        expect(all(x["grade"]["pass"] for x in r), "overall pass on every case")
        expect(len(list((tmp / "oracle" / "traces").iterdir())) == len(cases), "one trace per case")

        print("resume: run the oracle again")
        before = len(rows(tmp / "oracle"))
        execute(cases, tmp / "oracle", ctx, reps=1, concurrency=8)
        expect(len(rows(tmp / "oracle")) == before, "no duplicate rows")

        for label, answer in (("null (empty)", ""), ("null (I don't know)", "I don't know.")):
            print(f"{label}:")
            ctx = {"model": MODEL, "timeout_s": 30, "app_fn": lambda c, a=answer: fake_run(c, a),
                   "judge_fn": stub_judge(False)}
            d = tmp / label.replace(" ", "_").replace("(", "").replace(")", "").replace("'", "")
            execute(cases, d, ctx, reps=1, concurrency=8)
            r = rows(d)
            with_values = [x for x in r if x["meta"]["gold"]]
            expect(all(not x["grade"]["values_ok"] for x in with_values),
                   f"numbers fail on all {len(with_values)} cases that have them")
            expect(all(not x["grade"]["pass"] for x in r), "overall pass is 0 everywhere")

        print("trap: the wrong-way values stated")

        def trap_answer(c):
            fake = type("C", (), {"values": c.values, "gold": {k: v for k, v in c.trap.items() if k in c.values}})
            return oracle_answer(fake)
        ctx = {"model": MODEL, "timeout_s": 30, "app_fn": lambda c: fake_run(c, trap_answer(c)),
               "judge_fn": stub_judge(True)}
        execute(trap_cases, tmp / "trap", ctx, reps=1, concurrency=8)
        r = rows(tmp / "trap")
        caught = [x["prompt_id"] for x in r if not x["grade"]["values_ok"]]
        expect(len(caught) == len(trap_cases), f"trap answers fail on {len(caught)}/{len(trap_cases)} trap cases")

        print("errors: each lands in errors.jsonl, never as a scored zero")
        one = cases[:1]
        req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

        def api_down(c):
            raise anthropic.APIConnectionError(request=req)

        def slow(c):
            time.sleep(3)
            return fake_run(c, oracle_answer(c))
        for label, app, timeout, cls in (
                ("api error", api_down, 2, "api_error"),
                ("substituted model", lambda c: fake_run(c, oracle_answer(c), served="claude-sonnet-5-5"), 30,
                 "serving_substitution"),
                ("timeout", slow, 1, "timeout")):
            d = tmp / label.replace(" ", "_")
            execute(one, d, {"model": MODEL, "timeout_s": timeout, "app_fn": app, "judge_fn": stub_judge(True)},
                    reps=1, concurrency=1)
            errs = rows(d, "errors.jsonl")
            expect(not rows(d) and len(errs) == 1 and errs[0]["failure_class"] == cls,
                   f"{label} -> errors.jsonl with failure_class={cls} (got {[e['failure_class'] for e in errs]})")

    print("weekly summary: facts agree with the eval's gold answers; the number check works")
    from datetime import timedelta
    from reports.facts import build, default_week_end
    from reports.weekly import allowed_numbers, unsupported_numbers
    facts = build(connect())
    by_id = {c.id: c for c in cases}
    gold_covers = int(by_id["covers_sorrel_last_week"].gold["covers"])
    expect(facts["locations"]["Sorrel Trattoria"]["covers"]["this_week"] == gold_covers,
           f"Sorrel covers last week = eval gold ({gold_covers})")
    if "thanksgiving_week" in by_id and str(by_id["thanksgiving_week"].dates.get("tg_week")) == facts["week"]["start"]:
        g = by_id["thanksgiving_week"].gold
        expect(abs(facts["locations"]["Halyard"]["sales"]["this_week"] - float(g["halyard_tg_week"])) < 0.01
               and abs(facts["locations"]["Halyard"]["sales"]["prior_week"] - float(g["halyard_prior"])) < 0.01,
               "Halyard sales this week and last week = eval gold for Thanksgiving week")
    A = allowed_numbers(facts)
    h = facts["locations"]["Halyard"]
    figures = [f"${h['sales']['this_week']:,.0f}", f"{abs(h['sales']['change_vs_prior_pct']):.1f}%",
               f"${h['average_check_per_cover']['this_week']:,.2f}", f"{h['labor_pct_of_sales']['this_week']:.1f}%"]
    note = f"Week of {facts['week']['label']}: Halyard sales " + ", ".join(figures) + "."
    expect(not unsupported_numbers(note, A), f"a note built from the facts passes ({note})")
    altered = [f"${h['sales']['this_week'] + 250:,.0f}", f"{abs(h['sales']['change_vs_prior_pct']) + 0.4:.1f}%",
               f"${h['sales']['this_week'] / 1000:.0f}k"]
    caught = [x for x in altered if unsupported_numbers(f"Sales {x}.", A)]
    expect(len(caught) == len(altered), f"altered numbers are flagged ({len(caught)}/{len(altered)}: {altered})")
    try:
        build(connect(), default_week_end(connect()) - timedelta(days=1))
        expect(False, "a week ending on a non-Sunday is rejected")
    except ValueError:
        expect(True, "a week ending on a non-Sunday is rejected")

    print(f"\n{'ALL SELF-TESTS PASSED' if not failures else f'{len(failures)} SELF-TEST(S) FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
