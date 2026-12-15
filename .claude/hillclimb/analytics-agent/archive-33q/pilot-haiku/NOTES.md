# Pilot: choosing the judge (Haiku vs Sonnet)

6 cases x 3 reps (food_cost_trend, raise_prices, staffing_formula, labor_cost_trend,
top_bottom_dish, capacity), agent claude-opus-5-5, judged by claude-haiku-5-5. Spend $2.22.
Graded under the rubric *before* the post-pilot fixes in commit 7bf8215, so the capacity
results here use the old single capacity check.

## Step 1: known-bad answers (`evals.judge_check`)
Haiku failed all 75 known-bad answers (empty, "I don't know", an answer to a different
question) across the 25 judged cases. Spend $0.01. Necessary but not sufficient: these
answers are obviously bad, so both judges are expected to pass this.

## Step 2: second judge on real answers (`evals.rejudge --judge-model claude-sonnet-5-5`)
Same 18 answers re-graded by Sonnet. Spend $0.15.

- Criteria agree: 33/36 (92%). Case verdicts agree: 15/18.
- The three disagreements, reviewed by hand:

| Case / rep | Haiku | Sonnet | Who was right |
|---|---|---|---|
| raise_prices / 0, "doesn't invent information" | FAIL | PASS | Sonnet. The answer invented nothing and said the data can't show how guests react to bigger price rises. |
| raise_prices / 2, recommendation ranking | FAIL | PASS | Sonnet. Haiku called a correct dish "unverifiable" because the judge's reference list was too short (since widened). |
| capacity / 2, how full the room gets | PASS | FAIL | The rubric. It demanded a night-of-week breakdown that a good answer didn't give; the check was split into two (since fixed). |

## Decision
Judge = claude-sonnet-5-5. Haiku was wrong in both of its disagreements, and the cost
difference is negligible next to the agent (about $0.40 vs $0.03 per 99-answer run).
The pilot also led to two rubric fixes: the capacity check was split, and the raise_prices
reference now lists every dish whose cost changed.
