"""Load eval cases, fill in their dates, compute gold answers, and check the case set.

    .venv/bin/python -m evals.cases                       # check every case, write evals/cases.md
    .venv/bin/python -m evals.cases --db /tmp/s7.duckdb   # check against another build (no cases.md)

Checks, for each case: every gold query runs and returns exactly one row with the declared
columns and no NULLs; every _check_* assertion column is TRUE; and every trap query differs
from gold by more than the grading tolerance (otherwise the case couldn't catch the mistake
it targets). Run it against a few seeds to show the case set doesn't depend on one dataset.
"""
from __future__ import annotations

import argparse
import re
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from agent.tools import connect, format_rows
from .grading import TOLERANCE_TEXT, matches

HERE = Path(__file__).resolve().parent
CASES_PATH = HERE / "cases.toml"
TOKEN = re.compile(r"\{(\w+)(?::(\w+))?\}")


@dataclass
class Case:
    id: str
    tags: list[str]
    kind: str
    question: str
    gold_sql: str
    values: dict[str, str]
    checks: list[str]
    trap_sql: str | None = None
    reference_sql: str | list[str] | None = None
    params: dict[str, str] = field(default_factory=dict)
    # near-miss answers the judge must fail (label -> text), used by evals.judge_check
    bad_answers: dict[str, str] = field(default_factory=dict)
    # filled by compute():
    dates: dict = field(default_factory=dict)
    gold: dict = field(default_factory=dict)
    trap: dict = field(default_factory=dict)
    assertions: dict = field(default_factory=dict)
    reference: str = ""
    skip: str | None = None   # why the case doesn't apply to this dataset (e.g. no Thanksgiving)


def load(path: Path = CASES_PATH) -> list[Case]:
    raw = tomllib.loads(path.read_text())["case"]
    cases = [Case(**c) for c in raw]
    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    return cases


# ----------------------------------------------------------------------------- dates

def _month_add(first: date, n: int) -> date:
    m = first.month - 1 + n
    return date(first.year + m // 12, m % 12 + 1, 1)


def _most_recent(weekday: int, before: date) -> date:
    return before - timedelta(days=(before.weekday() - weekday) % 7 or 7)


def standard_dates(con) -> dict[str, date | None]:
    """Relative dates, resolved against dataset_info.as_of_date the same way the prompt tells
    the agent to resolve them."""
    today, start, end = con.sql(
        "SELECT as_of_date, data_start_date, data_end_date FROM dataset_info").fetchall()[0]
    this_month = today.replace(day=1)
    last_month = _month_add(this_month, -1)
    last_week_end = today - timedelta(days=today.weekday() + 1)
    first_nov = date(end.year, 11, 1)
    thanksgiving = first_nov + timedelta(days=(3 - first_nov.weekday()) % 7 + 21)
    return dict(
        today=today, data_start=start, data_end=end,
        last_saturday=_most_recent(5, today), last_tuesday=_most_recent(1, today),
        last_week_start=last_week_end - timedelta(days=6), last_week_end=last_week_end,
        last_month=last_month, last_month_end=this_month - timedelta(days=1),
        prev_month=_month_add(this_month, -2), prev_month_end=last_month - timedelta(days=1),
        cur_month=end.replace(day=1), cur_month_end=end,
        thanksgiving=thanksgiving if start <= thanksgiving <= end - timedelta(days=3) else None,
    )


TEXT_FORMATS = {
    "long": lambda d: f"{d:%A, %B} {d.day}",
    "full": lambda d: f"{d:%A, %B} {d.day}, {d.year}",
    "month": lambda d: f"{d:%B}",
    "month_year": lambda d: f"{d:%B %Y}",
    "md": lambda d: f"{d:%b} {d.day}",
    "weekday": lambda d: f"{d:%A}",
    "year": lambda d: str(d.year),
    "iso": lambda d: d.isoformat(),
}


def render(template: str, dates: dict, mode: str) -> str:
    """Fill {name} / {name:fmt} placeholders. mode='sql' -> DATE literal, 'text' -> words."""
    def sub(m):
        name, fmt = m.group(1), m.group(2)
        if name not in dates:
            raise KeyError(f"unknown date placeholder {{{name}}}")
        d = dates[name]
        if d is None:
            raise LookupError(name)
        if not isinstance(d, date):   # a text param (e.g. a word chosen from the data)
            return f"'{d}'" if mode == "sql" else str(d)
        if mode == "sql":
            return f"DATE '{d.isoformat()}'"
        return TEXT_FORMATS[fmt or "long"](d)
    return TOKEN.sub(sub, template)


def _as_date(v) -> date | None:
    if v is None:
        return None
    return v.date() if isinstance(v, datetime) else v


# ----------------------------------------------------------------------------- compute + validate

def _one_row(con, sql: str) -> dict:
    rel = con.sql(sql)
    rows = rel.fetchall()
    if not rows:
        return {}
    assert len(rows) == 1, f"expected 1 row, got {len(rows)}"
    return dict(zip(rel.columns, rows[0]))


def compute(cases: list[Case], con=None) -> list[Case]:
    """Resolve dates, render every template, and run the gold / trap / reference queries."""
    con = con or connect()
    base = standard_dates(con)
    for c in cases:
        try:
            dates = dict(base)
            for name, sql in c.params.items():
                dates[name] = _as_date(con.sql(render(sql, dates, "sql")).fetchall()[0][0])
            c.question = render(c.question, dates, "text")
            c.checks = [render(chk, dates, "text") for chk in c.checks]
            c.bad_answers = {k: render(v, dates, "text") for k, v in c.bad_answers.items()}
            c.gold_sql = render(c.gold_sql, dates, "sql")
            c.trap_sql = render(c.trap_sql, dates, "sql") if c.trap_sql else None
            refs = [c.reference_sql] if isinstance(c.reference_sql, str) else (c.reference_sql or [])
            refs = [render(r, dates, "sql") for r in refs]
            c.dates = {k: v for k, v in dates.items() if v is not None}
        except LookupError as e:
            c.skip = f"needs {e.args[0]}, which isn't in this dataset"
            continue
        try:
            row = _one_row(con, c.gold_sql)
            c.gold = {k: v for k, v in row.items() if k in c.values}
            c.assertions = {k: v for k, v in row.items() if k.startswith("_check")}
            if c.trap_sql:
                c.trap = _one_row(con, c.trap_sql)
            parts = []
            for r in refs:
                rel = con.sql(r)
                parts.append(format_rows(rel.columns, rel.fetchall()))
            c.reference = "\n\n".join(parts)
        except Exception as e:
            raise RuntimeError(f"case {c.id}: {e}") from e
    return cases


def validate(cases: list[Case]) -> list[str]:
    problems = []
    for c in cases:
        if c.skip:
            continue
        if c.kind not in ("answer", "decline"):
            problems.append(f"{c.id}: kind must be answer|decline")
        if c.kind == "answer" and not c.values and not c.checks:
            problems.append(f"{c.id}: answer case with nothing to grade")
        missing = set(c.values) - set(c.gold)
        if missing:
            problems.append(f"{c.id}: gold query lacks columns {sorted(missing)}")
        for col, v in c.gold.items():
            if v is None:
                problems.append(f"{c.id}: gold value {col} is NULL")
        for col, v in c.assertions.items():
            if v is not True:
                problems.append(f"{c.id}: sanity assertion {col} is {v}")
        if c.trap:
            # The trap must be wrong on at least one value, by more than the tolerance.
            distinguishable = [col for col in c.values
                               if not matches(c.values[col], c.gold[col], c.trap.get(col))]
            if not distinguishable:
                problems.append(f"{c.id}: trap answer is within tolerance of gold; case can't catch the mistake")
    return problems


# ----------------------------------------------------------------------------- review document

def render_markdown(cases: list[Case]) -> str:
    out = ["# Eval cases", "",
           "Generated by `python -m evals.cases` from `evals/cases.toml`. Gold values are computed",
           "from the database, never typed in, and every date is derived from `dataset_info.as_of_date`.", "",
           "| id | group | kind | gold values | trap (wrong-way) values |",
           "|---|---|---|---|---|"]
    for c in cases:
        if c.skip:
            out.append(f"| {c.id} | {c.tags[0]} | {c.kind} | skipped: {c.skip} | |")
            continue
        gold = ", ".join(f"{k}={_fmt(v)}" for k, v in c.gold.items()) or "-"
        trap = ", ".join(f"{k}={_fmt(v)}" for k, v in c.trap.items()) or "-"
        out.append(f"| {c.id} | {c.tags[0]} | {c.kind} | {gold} | {trap} |")
    out += ["", "Tolerances: " + TOLERANCE_TEXT, ""]
    for c in cases:
        if c.skip:
            continue
        out += [f"## {c.id}", "", f"**Question:** {c.question}", "",
                f"Tags: {', '.join(c.tags)} | kind: {c.kind}", ""]
        if c.gold:
            out.append("**Must contain:** " + "; ".join(
                f"{k} = {_fmt(v)} ({c.values[k]})" for k, v in c.gold.items()))
            out.append("")
        if c.checks:
            out.append("**Judged behaviours:**")
            out += [f"- {chk}" for chk in c.checks]
            out.append("")
        if c.trap:
            out.append("**Trap:** a query that misses the quirk gives " + ", ".join(
                f"{k} = {_fmt(v)}" for k, v in c.trap.items()))
            out.append("")
        if c.reference:
            out += ["<details><summary>Reference facts the judge sees</summary>", "", "```",
                    c.reference, "```", "", "</details>", ""]
        out += ["<details><summary>Gold SQL</summary>", "", "```sql", c.gold_sql.strip(), "```", "",
                "</details>", ""]
    return "\n".join(out)


def _fmt(v) -> str:
    return f"{v:,}" if isinstance(v, int) else str(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, help="database to check (default: warehouse/restaurant.duckdb)")
    args = ap.parse_args(argv)
    con = connect(args.db) if args.db else connect()
    cases = compute(load(), con)
    problems = validate(cases)
    if not args.db:
        (HERE / "cases.md").write_text(render_markdown(cases))
    live = [c for c in cases if not c.skip]
    n_answer = sum(c.kind == "answer" for c in live)
    seed = con.sql("SELECT generator_seed FROM dataset_info").fetchall()[0][0]
    print(f"seed {seed}: {len(live)} cases ({n_answer} answer, {len(live) - n_answer} decline); "
          f"{sum(bool(c.trap) for c in live)} with traps"
          + (f"; {len(cases) - len(live)} skipped" if len(live) < len(cases) else "")
          + ("" if args.db else ". Wrote evals/cases.md"))
    for c in cases:
        if c.skip:
            print(f"SKIPPED: {c.id}: {c.skip}")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
