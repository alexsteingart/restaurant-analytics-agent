"""The agent loop.

A hand-written loop on the Messages API rather than a framework or the SDK's tool
runner. It's about 60 lines, and owning it means every tool call (each SQL query,
its result, its timing) is recorded in a trace. The eval scorer and the README's
worked examples both read that trace.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import anthropic

from . import config
from .prompt import build_system_prompt
from .tools import Warehouse, timed


@dataclass
class Step:
    tool: str
    input: dict
    output: str
    is_error: bool
    ms: int


@dataclass
class Result:
    question: str
    answer: str
    status: str                      # answered | gave_up | refused | truncated
    steps: list[Step] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)
    turns: int = 0
    usage: dict = field(default_factory=lambda: dict(input=0, output=0, cache_read=0, cache_write=0))
    model: str = config.MODEL
    served_models: list[str] = field(default_factory=list)  # response.model for every turn
    transcript: list[dict] = field(default_factory=list)    # system/user/assistant/tool_call/tool_result turns

    @property
    def cost_usd(self) -> float:
        p = config.PRICE
        u = self.usage
        return (u["input"] * p["input"] + u["output"] * p["output"] + u["cache_read"] * p["cache_read"]
                + u["cache_write"] * p["cache_write"]) / 1_000_000

    @property
    def sql(self) -> list[str]:
        return [s.input["sql"] for s in self.steps if s.tool == "run_sql"]

    def to_json(self) -> str:
        d = asdict(self)
        d["cost_usd"] = round(self.cost_usd, 4)
        return json.dumps(d, indent=2, default=str)


class Agent:
    def __init__(self, with_docs: bool = True, effort: str = config.EFFORT, model: str = config.MODEL):
        config.load_dotenv()
        self.client = anthropic.Anthropic()
        self.wh = Warehouse(with_docs=with_docs)
        today, start, end = self.wh.con.sql(
            "SELECT as_of_date, data_start_date, data_end_date FROM dataset_info").fetchall()[0]
        self.system = build_system_prompt(today, start, end, with_docs=with_docs)
        self.tools = self.wh.tool_definitions()
        self.effort, self.model = effort, model

    def ask(self, question: str, on_step=None) -> Result:
        result = Result(question=question, answer="", status="answered", model=self.model,
                        transcript=[{"role": "system", "content": self.system},
                                    {"role": "user", "content": question}])
        try:
            return self._loop(result, on_step)
        except anthropic.APIError as e:
            e.partial_result = result  # so a caller can still count the tokens already billed
            raise

    def _loop(self, result: Result, on_step) -> Result:
        messages = [{"role": "user", "content": result.question}]
        for turn in range(1, config.MAX_TURNS + 1):
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=config.MAX_TOKENS,
                system=self.system,
                tools=self.tools,
                messages=messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},   # cache the growing prefix across loop turns
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",                   # if a safety classifier declines, retry on a fallback model
            )
            result.turns = turn
            self._add_usage(result, response.usage)
            result.model = response.model
            result.served_models.append(response.model)
            thinking = "\n\n".join(b.thinking for b in response.content if b.type == "thinking" and b.thinking)
            if thinking:
                result.thinking.append(thinking)
            self._record(result, response, thinking)

            if response.stop_reason == "refusal":
                result.status = "refused"
                result.answer = "I can't help with that request."
                return result
            if response.stop_reason == "max_tokens":
                result.status = "truncated"
                result.answer = _text(response) or "The answer was cut off before it finished."
                return result

            # Append the assistant turn unchanged (thinking blocks included): the API
            # requires the history it produced to come back exactly as it was sent.
            messages.append({"role": "assistant", "content": response.content})

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if not tool_uses:  # end_turn: the model has answered
                result.answer = _text(response)
                return result

            tool_results = []
            for tu in tool_uses:
                out, ms = timed(self.wh.call, tu.name, tu.input)
                step = Step(tool=tu.name, input=dict(tu.input), output=out.content, is_error=out.is_error, ms=ms)
                result.steps.append(step)
                result.transcript.append({"role": "tool_result", "name": tu.name,
                                          "content": ("ERROR: " if out.is_error else "") + out.content})
                if on_step:
                    on_step(step)
                tool_results.append({"type": "tool_result", "tool_use_id": tu.id,
                                     "content": out.content, "is_error": out.is_error})
            # All results for one assistant turn go back in a single user message.
            messages.append({"role": "user", "content": tool_results})

        result.status = "gave_up"
        result.answer = (f"I couldn't finish this within {config.MAX_TURNS} steps, so I'm not going "
                         "to give you a number I haven't checked. Try asking a narrower question.")
        return result

    @staticmethod
    def _record(result: Result, response, thinking: str) -> None:
        """Append this response to the trace: thinking rides on the first turn it preceded."""
        pending = thinking or None
        for block in response.content:
            if block.type == "text" and block.text.strip():
                result.transcript.append({"role": "assistant", "content": block.text.strip(),
                                          **({"thinking": pending} if pending else {})})
                pending = None
            elif block.type == "tool_use":
                result.transcript.append({"role": "tool_call", "name": block.name,
                                          "content": json.dumps(block.input, indent=2),
                                          **({"thinking": pending} if pending else {})})
                pending = None
        if pending:  # thinking with no visible output (e.g. a refusal)
            result.transcript.append({"role": "assistant", "content": "", "thinking": pending})

    @staticmethod
    def _add_usage(result: Result, usage) -> None:
        u = result.usage
        u["input"] += usage.input_tokens or 0
        u["output"] += usage.output_tokens or 0
        u["cache_read"] += usage.cache_read_input_tokens or 0
        u["cache_write"] += usage.cache_creation_input_tokens or 0


def _text(response) -> str:
    return "\n".join(b.text for b in response.content if b.type == "text").strip()
