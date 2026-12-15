"""Run the eval: every case x rep through the real agent, graded, written as each one finishes.

    .venv/bin/python -m evals.run --judge-model claude-sonnet-5-5 --reps 3            # baseline
    .venv/bin/python -m evals.run --judge-model ... --cases sales_last_saturday,capacity  # a pilot
    .venv/bin/python -m evals.run --judge-model ... --variant v1 --no-docs              # docs ablation
    .venv/bin/python -m evals.run --summary                                          # re-print scores

Output (the layout the claude-api skill's report builder and hillclimb loop read):
    .claude/hillclimb/analytics-agent/_state.json            metrics, harness paths, approved sha
    .claude/hillclimb/analytics-agent/<variant>/results.jsonl one row per (case, rep), written on completion
    .claude/hillclimb/analytics-agent/<variant>/errors.jsonl  failed attempts (never scored, re-run on resume)
    .claude/hillclimb/analytics-agent/<variant>/traces/<case>_rep<k>.json   full transcript

Properties, each one cheap to build in and expensive to discover missing mid-run:
  - Calls the real entry point, agent.core.Agent.ask: same prompt, tools, loop and guardrails
    as the CLI. The eval never rebuilds the API call itself.
  - Resume is keyed on (case, rep): a restart skips exactly what's already scored.
  - A hard wall-clock ceiling per case (agent + judge), recorded as a timeout, not a zero.
  - Jittered exponential backoff on 429 / overloaded / 5xx, with retry counts kept in the row.
  - Served-model assertion: every turn must come from the requested model. The agent allows a
    server-side fallback model in production; in an eval that would silently mix two models,
    so the attempt fails as serving_substitution instead.
  - Harness gate: refuses to run if the agent, grader, cases or this file changed since a
    person last approved them with --approve-harness. That flag is for the person running the
    eval to pass after reviewing a diff, not for an automated loop.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic

from agent import config
from agent.core import Agent
from agent.tools import connect
from .cases import Case, compute, load
from .grading import grade_values
from .judge import judge

ROOT = config.ROOT
FLOW = ROOT / ".claude" / "hillclimb" / "analytics-agent"
SELF = Path(__file__).resolve()
LOCKFILES = [ROOT / "requirements.txt"]
DEFAULT_HARNESS_PATHS = ["agent/config.py", "agent/core.py", "agent/prompt.py", "agent/tools.py",
                         "evals/cases.py", "evals/cases.toml", "evals/grading.py", "evals/judge.py",
                         "warehouse/schema.sql", "warehouse/generate.py"]
METRICS = [
    {"id": "pass", "label": "Pass", "kind": "binary"},
    {"id": "values_ok", "label": "Numbers right", "kind": "binary"},
    {"id": "checks_ok", "label": "Behaviors OK", "kind": "binary"},
]
PERF_FIELDS = [{"id": "latency_s", "label": "Latency", "unit": "s"},
               {"id": "tool_calls", "label": "Tool calls"},
               {"id": "sql_errors", "label": "SQL errors"}]
# $/MTok: input, output, cache read, cache write (1.25x input). From the claude-api skill's model table.
PRICES = {"claude-opus-5-5": (4.00, 20.00, 0.20, 5.00), "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
          "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125)}
TRANSIENT = (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError)


class AttemptFailed(Exception):
    def __init__(self, failure_class: str, message: str, run=None, judge_model=None, judge_usage=None):
        super().__init__(message)
        self.failure_class, self.run = failure_class, run
        self.judge_model, self.judge_usage = judge_model, judge_usage


# ----------------------------------------------------------------------------- harness gate

def harness_sha(state: dict) -> tuple[str, list[str]]:
    paths = sorted({SELF, *[p for p in LOCKFILES if p.exists()],
                    *[(ROOT / p).resolve() for p in state.get("harness_paths", DEFAULT_HARNESS_PATHS)]})
    h, hashed = hashlib.sha256(), []
    for p in paths:
        rel = str(p.relative_to(ROOT))
        h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
        hashed.append(rel)
    return h.hexdigest(), hashed


def check_harness(state_path: Path, state: dict, approve: bool) -> None:
    sha, hashed = harness_sha(state)
    if state.get("harness_sha") == sha:
        return
    if approve:
        state["harness_sha"] = sha
        state_path.write_text(json.dumps(state, indent=2) + "\n")
        print(f"harness approved: sha256 {sha[:12]} over {len(hashed)} files recorded in {state_path.relative_to(ROOT)}",
              file=sys.stderr)
        return
    if state.get("harness_sha") is None:
        print(f"No approved harness yet (sha {sha[:12]} over: {', '.join(hashed)}).\n"
              "Review the agent, cases and grader, then run once with --approve-harness.", file=sys.stderr)
    else:
        print(f"The harness changed since it was last approved ({state['harness_sha'][:12]} -> {sha[:12]}).\n"
              "Review the diff, then re-run with --approve-harness.", file=sys.stderr)
    sys.exit(2)


def load_state(flow: Path) -> tuple[Path, dict]:
    path = flow / "_state.json"
    if path.exists():
        return path, json.loads(path.read_text())
    flow.mkdir(parents=True, exist_ok=True)
    state = {"flow": "analytics-agent", "metrics": METRICS, "perf_fields": PERF_FIELDS,
             "harness_paths": DEFAULT_HARNESS_PATHS, "prices": {m: {"in": p[0], "out": p[1]} for m, p in PRICES.items()}}
    path.write_text(json.dumps(state, indent=2) + "\n")
    return path, state


# ----------------------------------------------------------------------------- one case

def with_backoff(fn, retries: dict, key: str, deadline: float, tries: int = 5):
    for attempt in range(tries):
        if time.monotonic() >= deadline:
            raise AttemptFailed("timeout", "wall-clock ceiling reached before attempt")
        try:
            return fn()
        except TRANSIENT as e:
            delay = min(60.0, 2.0 ** attempt) * (0.5 + random.random())
            if attempt == tries - 1 or time.monotonic() + delay >= deadline:
                raise AttemptFailed("api_error", f"{type(e).__name__} after {attempt + 1} attempts: {e}",
                                    run=getattr(e, "partial_result", None)) from e
            retries[key] += 1
            time.sleep(delay)


def served_ok(requested: str, served: str) -> bool:
    """Exact match, or a documented alias -> dated snapshot resolution."""
    if served == requested:
        return True
    base = requested.removesuffix("-latest").removesuffix("-0")
    rest = served[len(base):] if served.startswith(base) else None
    return rest is not None and len(rest) in (9, 11) and rest[0] in "-@" and rest[1:].replace("-", "").isdigit()


def oracle_answer(case: Case) -> str:
    """An answer that states every gold value the way a person would. Used by the self-test."""
    fmt = {"money": lambda v: f"${float(v):,.2f}", "pct": lambda v: f"{float(v):.2f}%",
           "count": lambda v: f"{int(v):,}", "hours": lambda v: f"{float(v):.2f} hours",
           "minutes": lambda v: f"{float(v):.1f} minutes", "score": lambda v: f"{float(v):.2f}",
           "nps": lambda v: f"{float(v):.1f}", "text": str}
    return "Here are the numbers. " + "; ".join(f"{k}: {fmt[case.values[k]](v)}" for k, v in case.gold.items())


def grade(case: Case, answer: str, ctx: dict, retries: dict, deadline: float) -> dict:
    values = grade_values(answer, case.gold, case.values) if case.gold else {}
    verdicts, j_model, j_usage = [], None, None
    if case.checks:
        if ctx["judge_fn"] is None:
            raise AttemptFailed("config", "case has judged checks but no --judge-model was given")
        try:
            v = with_backoff(lambda: ctx["judge_fn"](case, answer), retries, "judge", deadline)
        except AttemptFailed:
            raise
        except Exception as e:
            raise AttemptFailed("judge_error", f"{type(e).__name__}: {e}",
                                judge_model=getattr(e, "judge_model", None),
                                judge_usage=getattr(e, "judge_usage", None)) from e
        verdicts = list(zip(case.checks, v.passed, v.reasoning))
        j_model, j_usage = v.model, v.usage
    values_ok = all(values.values())
    checks_ok = all(p for _, p, _ in verdicts)
    return {
        "grade": {"pass": int(values_ok and checks_ok), "values_ok": int(values_ok), "checks_ok": int(checks_ok)},
        "explanation": {
            "values_ok": "; ".join(f"{k} = {case.gold[k]}: {'found' if ok else 'MISSING'}" for k, ok in values.items())
                         or "no numeric values to check",
            "checks_ok": "\n".join(f"{'PASS' if p else 'FAIL'}: {c} -- {r}" for c, p, r in verdicts)
                         or "no judged behaviours",
        },
        "values": values, "checks": [{"criterion": c, "pass": p, "reasoning": r} for c, p, r in verdicts],
        "judge_model": j_model, "judge_usage": j_usage,
    }


def run_one(case: Case, rep: int, ctx: dict) -> dict:
    retries = defaultdict(int)
    deadline = time.monotonic() + (ctx["timeout_s"] or 1e9)
    t_attempt = time.monotonic()

    def attempt():
        nonlocal t_attempt
        t_attempt = time.monotonic()
        return ctx["app_fn"](case)

    run = with_backoff(attempt, retries, "app", deadline)
    latency = time.monotonic() - t_attempt
    bad = [m for m in run.served_models if not served_ok(ctx["model"], m)]
    if bad:
        raise AttemptFailed("serving_substitution", f"served by {sorted(set(bad))}, requested {ctx['model']}", run=run)
    g = grade(case, run.answer, ctx, retries, deadline)
    meta = {"agent_status": run.status, "turns": run.turns, "gold": {k: str(v) for k, v in case.gold.items()},
            "values": g["values"], "checks": g["checks"], **{f"{k}_retries": v for k, v in retries.items() if v}}
    if run.status == "refused":
        meta["failure_class"] = "refusal"
    return {
        "prompt_id": case.id, "rep": rep, "prompt": case.question, "tags": case.tags,
        "model": run.model, "served_models": sorted(set(run.served_models)),
        "usage": {"input_tokens": run.usage["input"], "output_tokens": run.usage["output"],
                  "cache_read_input_tokens": run.usage["cache_read"],
                  "cache_creation_input_tokens": run.usage["cache_write"]},
        "stop_reason": run.status,
        "status": "truncated" if run.status == "truncated" else "ok",
        "judge_model": g["judge_model"], "judge_usage": g["judge_usage"],
        "latency_s": round(latency, 2), "tool_calls": len(run.steps),
        "sql_errors": sum(s.is_error for s in run.steps if s.tool == "run_sql"),
        "answer": run.answer,
        "grade": g["grade"], "explanation": g["explanation"], "meta": meta,
        "_transcript": run.transcript + ([] if run.transcript and run.transcript[-1]["role"] == "assistant"
                                         else [{"role": "assistant", "content": run.answer}]),
    }


def with_ceiling(fn, seconds: float | None):
    """Run fn in a daemon thread; give up after `seconds`. The thread may keep running (the
    API call can't be aborted), but the case is failed and its worker slot is freed."""
    box = {}

    def target():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001 -- re-raised below in the calling thread
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        raise AttemptFailed("timeout", f"exceeded the {seconds:.0f}s wall-clock ceiling")
    if "error" in box:
        raise box["error"]
    return box["value"]


# ----------------------------------------------------------------------------- the run

def execute(cases: list[Case], vdir: Path, ctx: dict, reps: int, concurrency: int) -> tuple[int, int]:
    (vdir / "traces").mkdir(parents=True, exist_ok=True)
    results_path, errors_path = vdir / "results.jsonl", vdir / "errors.jsonl"
    for p in (results_path, errors_path):  # isolate a torn last line from a crash
        if p.exists() and p.read_text() and not p.read_text().endswith("\n"):
            with p.open("a") as f:
                f.write("\n")
    done = set()
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["prompt_id"], r["rep"]))
    tasks = [(c, rep) for c in cases for rep in range(reps) if (c.id, rep) not in done]
    print(f"[{vdir.name}] {len(tasks)} of {len(cases) * reps} (case, rep) to run", file=sys.stderr)

    lock = threading.Lock()
    ok = failed = 0
    t0 = time.monotonic()

    def work(case, rep):
        t_case = time.monotonic()
        try:
            row = with_ceiling(lambda: run_one(case, rep, ctx), ctx["timeout_s"])
        except Exception as e:  # noqa: BLE001 -- every failure is recorded, never scored
            run = getattr(e, "run", None)
            err = {"prompt_id": case.id, "rep": rep,
                   "failure_class": getattr(e, "failure_class", "error"), "error": f"{type(e).__name__}: {e}",
                   "model": getattr(run, "model", None),
                   "usage": getattr(run, "usage", None),
                   "judge_model": getattr(e, "judge_model", None), "judge_usage": getattr(e, "judge_usage", None),
                   "latency_s": round(time.monotonic() - t_case, 2)}
            with lock:
                with errors_path.open("a") as f:
                    f.write(json.dumps(err, default=str) + "\n")
            return False, f"{case.id} rep{rep} FAILED ({err['failure_class']}): {e}"
        transcript = row.pop("_transcript")
        with lock:
            with results_path.open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            (vdir / "traces" / f"{case.id}_rep{rep}.json").write_text(json.dumps(transcript, indent=2, default=str))
        return True, f"{case.id} rep{rep}: pass={row['grade']['pass']}"

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(work, c, rep) for c, rep in tasks]
        last = time.monotonic()
        for fut in as_completed(futures):
            success, msg = fut.result()
            ok, failed = ok + success, failed + (not success)
            print(f"  {msg}", file=sys.stderr)
            if time.monotonic() - last > 30 or ok + failed == len(tasks):
                el = time.monotonic() - t0
                line = (f"[{vdir.name}] {ok + failed}/{len(tasks)} done ({ok} ok, {failed} failed), {el:.0f}s elapsed"
                        + (f", ~{el / (ok + failed) * (len(tasks) - ok - failed):.0f}s left" if ok + failed else ""))
                print(line, file=sys.stderr)
                (vdir / "progress.txt").write_text(line + "\n")
                last = time.monotonic()
    return ok, failed


# ----------------------------------------------------------------------------- summary

def cost(model: str | None, usage: dict | None) -> float:
    if not model or not usage or model not in PRICES:
        return 0.0
    i, o, cr, cw = PRICES[model]
    return (usage.get("input_tokens", usage.get("input", 0)) * i + usage.get("output_tokens", usage.get("output", 0)) * o
            + usage.get("cache_read_input_tokens", usage.get("cache_read", 0)) * cr
            + usage.get("cache_creation_input_tokens", usage.get("cache_write", 0)) * cw) / 1e6


def summarize(vdir: Path) -> str:
    rows = [json.loads(l) for l in (vdir / "results.jsonl").read_text().splitlines() if l.strip()] \
        if (vdir / "results.jsonl").exists() else []
    errs = [json.loads(l) for l in (vdir / "errors.jsonl").read_text().splitlines() if l.strip()] \
        if (vdir / "errors.jsonl").exists() else []
    if not rows:
        return f"[{vdir.name}] no results yet"
    by_case = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            by_case[(r["tags"][0], r["prompt_id"])].append(r)
    lines = [f"[{vdir.name}] {len(by_case)} cases, {len(rows)} scored attempts, {len(errs)} failed attempts, "
             f"{sum(r['status'] == 'truncated' for r in rows)} truncated"]

    def score(case_keys, metric):
        means = [sum(r["grade"][metric] for r in by_case[k]) / len(by_case[k]) for k in case_keys]
        n = len(means)
        m = sum(means) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in means) / (n - 1)) if n > 1 else 0.0
        return m, 1.96 * sd / math.sqrt(n) if n > 1 else float("nan"), n

    groups = defaultdict(list)
    for k in by_case:
        groups[k[0]].append(k)
    for label, keys in [("ALL", list(by_case))] + sorted(groups.items()):
        cells = []
        for metric in ("pass", "values_ok", "checks_ok"):
            m, half, n = score(keys, metric)
            cells.append(f"{metric} {100 * m:5.1f}%" + (f" ±{100 * half:4.1f}" if n > 1 else ""))
        lines.append(f"  {label:<13} n={len(keys):>2}  " + "  ".join(cells))
    agent_cost = sum(cost(r["model"], r["usage"]) for r in rows) + sum(cost(e.get("model"), e.get("usage")) for e in errs)
    judge_cost = sum(cost(r.get("judge_model"), r.get("judge_usage")) for r in rows) \
        + sum(cost(e.get("judge_model"), e.get("judge_usage")) for e in errs)
    lat = sorted(r["latency_s"] for r in rows)
    lines.append(f"  spend: agent ${agent_cost:.2f} + judge ${judge_cost:.2f} = ${agent_cost + judge_cost:.2f} "
                 f"(${(agent_cost + judge_cost) / len(rows):.3f}/attempt); latency median {lat[len(lat) // 2]:.0f}s, "
                 f"max {lat[-1]:.0f}s")
    lines.append("  ± is a 95% interval over case means; a difference smaller than it is noise.")
    failing = sorted({r["prompt_id"] for r in rows if r["status"] == "ok" and not r["grade"]["pass"]})
    if failing:
        lines.append("  failing cases: " + ", ".join(failing))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the analytics-agent eval.")
    ap.add_argument("--flow", type=Path, default=FLOW)
    ap.add_argument("--variant", default="baseline", help="'baseline' or v<N>")
    ap.add_argument("--model", default=config.MODEL, help="model under test")
    ap.add_argument("--effort", default=config.EFFORT)
    ap.add_argument("--no-docs", action="store_true", help="hide schema comments + metric definitions")
    ap.add_argument("--judge-model", help="model for the judged checks; must not be the model under test")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout-s", type=float, default=600, help="per-case wall-clock ceiling (0 = none)")
    ap.add_argument("--cases", help="comma-separated case ids (default: all)")
    ap.add_argument("--summary", action="store_true", help="print scores for --variant and exit")
    ap.add_argument("--approve-harness", action="store_true",
                    help="record the current harness as reviewed (for the person running the eval)")
    args = ap.parse_args(argv)

    import re
    if not re.fullmatch(r"baseline|v[1-9]\d*", args.variant):
        ap.error("--variant must be 'baseline' or 'v<N>' (the report ignores other names)")
    vdir = args.flow / args.variant
    if args.summary:
        print(summarize(vdir))
        return 0
    if args.judge_model and args.judge_model == args.model:
        ap.error("the judge must not be the model under test")

    state_path, state = load_state(args.flow)
    check_harness(state_path, state, args.approve_harness)

    # A variant's settings are fixed when it starts; resuming with different ones would mix runs.
    # The harness version is part of the settings: resuming a variant after the cases or grader
    # changed would silently keep answers graded under the old version.
    settings = {"model": args.model, "effort": args.effort, "with_docs": not args.no_docs,
                "judge_model": args.judge_model, "harness_sha": harness_sha(state)[0][:12]}
    vdir.mkdir(parents=True, exist_ok=True)
    cfg_path = vdir / "run_config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != settings:
        print(f"{cfg_path.relative_to(ROOT)} was started with {cfg_path.read_text().strip()}; "
              f"refusing to resume with {settings}. Use a new --variant.", file=sys.stderr)
        return 2
    cfg_path.write_text(json.dumps(settings, indent=2) + "\n")

    cases = [c for c in compute(load(), connect()) if not c.skip]
    if args.cases:
        wanted = set(args.cases.split(","))
        unknown = wanted - {c.id for c in cases}
        if unknown:
            ap.error(f"unknown case ids: {sorted(unknown)}")
        cases = [c for c in cases if c.id in wanted]
    if any(c.checks for c in cases) and not args.judge_model:
        ap.error("some cases have judged checks: pass --judge-model (e.g. claude-sonnet-5-5)")

    today = next(iter(cases)).dates["today"].strftime("%A, %B %-d, %Y") if cases else ""
    local = threading.local()

    def app_fn(case):
        if not hasattr(local, "agent"):  # one agent (client + read-only DB connection) per worker thread
            local.agent = Agent(with_docs=not args.no_docs, effort=args.effort, model=args.model)
        return local.agent.ask(case.question)

    jclient = anthropic.Anthropic() if args.judge_model else None
    ctx = {"model": args.model, "timeout_s": args.timeout_s or None, "app_fn": app_fn,
           "judge_fn": (lambda case, answer: judge(jclient, args.judge_model, question=case.question, answer=answer,
                                                   criteria=case.checks, today=today, reference=case.reference,
                                                   gold={k: str(v) for k, v in case.gold.items()}))
           if args.judge_model else None}
    ok, failed = execute(cases, vdir, ctx, args.reps, args.concurrency)
    print(summarize(vdir))
    return 1 if failed else 0


if __name__ == "__main__":
    config.load_dotenv()
    sys.exit(main())
