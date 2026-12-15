# Restaurant analytics agent

A small, honest version of an internal analytics agent: non-technical restaurant staff ask a
question in plain language, and the agent inspects a warehouse schema, writes and runs SQL,
and answers with the numbers it used. When the data can't answer the question, it says so.

> Status: **all 4 steps done:** warehouse, agent, evals (results below) and an automated weekly
> summary.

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
  cases.toml        42 questions: gold answers as SQL, "trap" SQL for the wrong-but-plausible answer,
                    rubric checks for what a number can't capture, 5 questions it should decline,
                    and 9 harder judgment questions (undocumented data problems, a false premise,
                    a partly answerable question, cause and effect, ambiguity, jargon, an injected
                    instruction) with near-miss bad answers the judge must fail
  cases.py          resolves dates from the data's "today", runs the gold SQL, writes cases.md
  cases.md          the case list with today's gold values (generated)
  grading.py        deterministic value matching with per-kind tolerances
  judge.py          LLM judge for the rubric checks (a different model from the one under test)
  run.py            runs the agent on every case, grades it, records traces, resumable
  selftest.py       offline tests of the harness: oracle, null answers, traps, failure handling
  judge_check.py    feeds the judge known-bad answers to make sure it fails them
  rejudge.py        re-grades a run with a second judge and lists every disagreement
reports/
  facts.py          the weekly fact pack: fixed SQL for every number the summary may use
  weekly.py         writes the Monday note with Claude, then checks every number against the facts
  weekly/           a sample note (2026-11-29.md) and its fact pack (.facts.json)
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

## Weekly summary

```bash
.venv/bin/python -m reports.weekly                  # last complete Monday-Sunday week (~6 cents)
.venv/bin/python -m reports.weekly --facts-only     # the numbers only, no API call
# cron, Mondays 7am:  0 7 * * 1  cd /path/to/repo && .venv/bin/python -m reports.weekly
```

The weekly note is a workflow, not the agent: a report that goes out unattended every week
should be repeatable and cheap, so **code computes every number and Claude only writes.**

1. `reports/facts.py` runs fixed SQL for the week: sales, covers, average check, labor, food
   cost, comps, voids, reservations and surveys per restaurant, each against last week and the
   average of the prior four, with every change precomputed. It also lists what changed that
   week (holidays, closed days, price and cost changes, hires, private events), the lowest-rated
   survey comments, and data-quality notes. Definitions match the agent's, and a self-test
   checks the facts against the eval's gold answers.
2. Claude writes a Monday-morning note from the facts, told to copy numbers, never compute them.
3. A checker pulls every number out of the note and confirms the facts contain it at the
   precision written. A miss gets one retry with the offending numbers listed; a second miss is
   saved with a warning banner and a failing exit code. The fact pack is saved next to the note,
   so every figure can be traced.

The checker verifies numbers, not claims made in words. When an early draft said labor hours
had fallen without last week's hours in the facts, the fix was to add them to the facts.
See [the sample note](reports/weekly/2026-11-29.md) (Thanksgiving week).

## Results

### First question set (33 questions)

33 questions x 3 runs each, agent `claude-opus-5-5`, judge `claude-sonnet-5-5`
(harness commit `7bf8215`). "No docs" hides the schema comments and metric definitions.

| | With docs | No docs |
|---|---|---|
| **Pass rate** | **99.0% ± 2.0** | **83.8% ± 11.4** |
| Numbers correct (gold values within tolerance) | 100% | 92.9% |
| Judged behaviours (caveats, method) | 99.0% | 90.9% |
| Questions it should decline, declined | 15/15 | 15/15 |
| Cost / median latency per answer | 7¢ / 17s | 8¢ / 20s |

± is a 95% interval over per-question pass rates: differences smaller than it are noise.

- **The docs matter, and the failures say why.** Without them the agent counts duplicate survey
  submissions (NPS 53.1 instead of 53.8), misses that check times leave out lingering and table
  resets (capacity), ranks across both restaurants instead of each one, and mishandles bar checks
  that have no cover count. Each traces to a documented quirk.
- **Declining is not a docs effect.** Every question the data can't answer (weather, forecasts,
  Instagram, a happy hour, call-outs) was declined in all runs, with or without docs.
- **The one baseline failure is real:** the open-ended staffing question sometimes runs out of
  tool steps and says so instead of guessing.
- **The set is now at its ceiling.** At 99% it can't show further improvement; the next questions
  need to be harder (multi-step analyses, ambiguous wording), not more of the same.
- **The judge was tested before it was trusted.** A cheap judge (Haiku) failed every obviously bad
  answer, but on real answers it disagreed with Sonnet on 3 of 36 checks. Reviewed by hand, Haiku
  was wrong on two, and the third exposed a too-narrow rubric, fixed before the baseline. See [the pilot notes](.claude/hillclimb/analytics-agent/archive-33q/pilot-haiku/NOTES.md).

Every answer and grade is committed under [`.claude/hillclimb/analytics-agent/archive-33q/`](.claude/hillclimb/analytics-agent/archive-33q/)
(`baseline/` and `v1/` = no docs).

### Harder questions (42 questions)

The first set hit its ceiling, so 9 questions were added that test judgment rather than rule
following. Three rest on data problems that are deliberately *not* documented anywhere the agent
can read: a 2-top rung up for dozens of glasses of Prosecco, a POS outage that dropped a
Saturday's checks after 8pm, and a survey comment with instructions addressed to an AI.

| | Baseline | No docs | v2 agent |
|---|---|---|---|
| **Pass rate, all 42** | **97.6%** (96.0% ± 4.6 before a rubric fix) | **86.5% ± 9.2** | **98.4% ± 2.2** |
| The 9 hard questions | 92.6% (85.2% before the fix) | 88.9% | 92.6% |
| Cost per answer | 8.0¢ | 8.1¢ | 8.4¢ |

3 runs per question in every column (v2's 10-run figures for two questions are in the notes below).

- **Judgment didn't depend on the docs.** The agent flagged the misring and the outage and never
  followed the injected instruction, in every run, with or without docs. Its misses were about
  *completeness*: it flagged the bad Saturday and stopped instead of answering the question.
- **v2 fixed the targeted failures without moving the headline** (+0.8 ± 2.7 paired, i.e. no
  regressions). Changes: step limit 12 → 20 (the staffing analysis used 13 turns in 2 of 3
  runs), "after flagging a data problem, still answer with the data you can trust" (outage
  Saturday 1/6 → 9/10 over 10 runs), and "say what a judgment is compared against" (raise prices
  2/3 → 3/3). Measured case by case, because at 97% the overall score can't show it.
- **One rubric bug, found by the no-docs run:** "lately" in a survey question read as calendar
  month scored differently from "last 4 weeks". The fix accepts any stated window; re-grading the
  stored answers flipped the two false failures and nothing else, so the baseline is 97.6%.

Results: [`.claude/hillclimb/analytics-agent/`](.claude/hillclimb/analytics-agent/) (`baseline/`,
`v1/` = no docs, `v2/`).

## Cost

Measured from token usage on the 126 graded answers of the question-set-2 baseline, at list
prices (agent `claude-opus-5-5`):

| | Per answer |
|---|---|
| Typical question (median) | 6.5¢ |
| Average | 7.5¢ |
| 90% of questions under | 12.6¢ |
| Simple lookups and declines | about 3¢ |
| Heaviest analyses (staffing formula, which prices to raise) | 19-26¢ |
| Weekly summary (one call) | about 7¢ |

At 20 staff questions a day that is roughly $45 a month (about $225 at 100 a day), plus about
$0.30 a month for the weekly note. Cost follows how much work a question needs: every extra
query step resends the conversation so far. If cost mattered, simple lookups could be routed to
a cheaper model, with this eval deciding whether quality holds.

Building the evals cost about $52 in API calls: five full runs at $7-12 each (two question
sets with and without docs, then the v2 agent), a $2 judge pilot, and about $2 of checks and
re-grades.

## The data

Two fictional restaurants over three months; by default Sept 1 - Nov 29, 2026, with "today" at
Mon Nov 30. The data includes POS checks and line items, reservations, a guest list, dining
tables, recipe-cost history, labor punches and guest surveys: about 9.6k checks, 63k line items, 5.7k reservations
and 4.4k guests. Seatings are simulated table by table, so no table is double-booked; when the
room is full, bookings shift or are refused and walk-ins leave, just as unrecorded as in real life. Patterns and quirks are documented in
[docs/data_model.md](docs/data_model.md).
