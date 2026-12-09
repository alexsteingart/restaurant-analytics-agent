# Restaurant analytics agent

A small, honest version of an internal analytics agent: non-technical restaurant staff ask a
question in plain language, and the agent inspects a warehouse schema, writes and runs SQL,
and answers with the numbers it used. When the data can't answer the question, it says so.

> Status: **step 2 of 4 done.** Warehouse and agent work. Next: the eval set, then the weekly summary.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python warehouse/generate.py     # builds warehouse/restaurant.duckdb (~2s, deterministic)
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
evals/              (next) 15-20 questions with gold answers stored as SQL + a scoring script
reports/            (stretch) automated weekly summary
```

## The data

Two fictional restaurants, Sept 1 - Nov 29, 2026, with "today" fixed at Mon Nov 30. The data
includes POS checks and line items, reservations, labor punches and guest surveys: about 12k
checks and 85k line items. Patterns and quirks are documented in
[docs/data_model.md](docs/data_model.md).
