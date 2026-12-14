# Restaurant analytics agent

A small, honest version of an internal analytics agent: non-technical restaurant staff ask a
question in plain language, and the agent inspects a warehouse schema, writes and runs SQL,
and answers with the numbers it used. When the data can't answer the question, it says so.

> Status: **step 3 of 4 in progress.** Warehouse, agent and eval harness work; the baseline eval run
> is next, then the weekly summary.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python warehouse/generate.py     # builds warehouse/restaurant.duckdb (deterministic per seed)
.venv/bin/python warehouse/generate.py --seed 7 --as-of 2027-03-01 --out /tmp/other.duckdb   # a different world
echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env    # key from platform.claude.com/settings/keys

.venv/bin/python -m agent "What was labor cost as a % of sales last Saturday?"
.venv/bin/python -m agent --trace "..."     # show every tool call and SQL query
.venv/bin/python -m agent --no-docs "..."   # hide schema comments + metric definitions (ablation)
.venv/bin/python -m agent                   # interactive
```

## Layout

```
warehouse/
  schema.sql        star schema with COMMENT ON docs (stored in the catalog; the agent reads them)
  generate.py       seeded mock-data generator; asserts every documented quirk is present
docs/
  data_model.md     metric definitions, calendar, cause-and-effect, data-quality quirks
agent/
  tools.py          list_tables, describe_table, run_sql + database guardrails
  prompt.py         system prompt: dates, metric definitions, honesty rules, answer format
  core.py           the agent loop on the Claude Messages API; records a trace of every tool call
  __main__.py       command line
evals/
  cases.toml        33 questions: gold answers as SQL, "trap" SQL for the wrong-but-plausible answer,
                    rubric checks for what a number can't capture, and 5 questions it should decline
  cases.py          resolves dates from the data's "today", runs the gold SQL, writes cases.md
  cases.md          the case list with today's gold values (generated)
  grading.py        deterministic value matching with per-kind tolerances
  judge.py          LLM judge for the rubric checks (a different model from the one under test)
  run.py            runs the agent on every case, grades it, records traces, resumable
  selftest.py       offline tests of the harness: oracle, null answers, traps, failure handling
  judge_check.py    feeds the judge known-bad answers to make sure it fails them
  rejudge.py        re-grades a run with a second judge and lists every disagreement
reports/            (stretch) automated weekly summary
```

## Evals

Gold answers are SQL, not numbers, and every date in a question ("last Saturday", "the month of
the private event") is derived from the dataset's as-of date. Regenerating with a different seed
or as-of date changes every number, and the eval still knows the right answer.

```bash
.venv/bin/python -m evals.cases                      # compute gold values, sanity-check, write cases.md
.venv/bin/python -m evals.selftest                   # offline harness tests (no API calls)
.venv/bin/python -m evals.run --judge-model claude-sonnet-5-5 --reps 3          # baseline
.venv/bin/python -m evals.run --judge-model claude-sonnet-5-5 --variant v1 --no-docs   # ablation
.venv/bin/python -m evals.run --variant baseline --summary
```

The runner refuses to start until the person running it has reviewed the agent, cases and grader
and recorded that with `--approve-harness`; any later change to those files needs a fresh approval,
so results from different harness versions are never mixed.

## The data

Two fictional restaurants over three months; by default Sept 1 - Nov 29, 2026, with "today" at
Mon Nov 30. The data includes POS checks and line items, reservations, a guest list, dining
tables, recipe-cost history, labor punches and guest surveys: about 9.6k checks, 63k line items, 5.7k reservations
and 4.4k guests. Seatings are simulated table by table, so no table is double-booked; when the
room is full, bookings shift or are refused and walk-ins leave, just as unrecorded as in real life. Patterns and quirks are documented in
[docs/data_model.md](docs/data_model.md).
