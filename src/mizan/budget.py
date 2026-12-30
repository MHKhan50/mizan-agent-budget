"""A token budget for one agent run: every model call is checked before it is made, and the agent's answer mode steps
down as the budget runs out instead of failing at the limit.

Modes, from most to least expensive:

    full      normal answers
    concise   shorter answers (the output cap is cut to a third)
    summary   only a one-paragraph summary of what is known so far
    stop      no more model calls; the run ends and asks a person

The thresholds are shares of the budget still left. A call that would overrun the hard limit is refused before it is
sent, so the limit can never be exceeded by one large call. Every call is written to a ledger with its cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field

MODES = ("full", "concise", "summary", "stop")


def estimate_tokens(text: str) -> int:
    """A conservative token count without a tokenizer: about four characters per token for English and Roman Urdu,
    two for Urdu or Arabic script (each letter takes more bytes and more tokens), and never less than one."""
    if not text:
        return 0
    rtl = sum("\u0600" <= ch <= "\u06ff" for ch in text)
    return max(1, round((len(text) - rtl) / 4 + rtl / 2))


@dataclass
class Price:
    """Cost per million tokens, in pounds; zero for a local model."""
    input_per_m: float = 0.0
    output_per_m: float = 0.0

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.input_per_m + tokens_out * self.output_per_m) / 1_000_000


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Budget:
    limit: int                                   # tokens, input + output
    concise_below: float = 0.40                  # switch to concise when less than 40% is left
    summary_below: float = 0.15
    stop_below: float = 0.03
    max_output: int = 1024                       # output cap in full mode
    price: Price = field(default_factory=Price)
    used: int = 0
    ledger: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if self.limit <= 0:
            raise ValueError("limit must be positive")
        if not 0 < self.stop_below < self.summary_below < self.concise_below < 1:
            raise ValueError("thresholds must satisfy 0 < stop < summary < concise < 1")

    @property
    def left(self) -> int:
        return max(0, self.limit - self.used)

    @property
    def share_left(self) -> float:
        return self.left / self.limit

    @property
    def mode(self) -> str:
        s = self.share_left
        if s < self.stop_below:
            return "stop"
        if s < self.summary_below:
            return "summary"
        if s < self.concise_below:
            return "concise"
        return "full"

    def output_cap(self) -> int:
        """The most output tokens the next call may ask for, given the mode and what is left."""
        cap = {"full": self.max_output, "concise": self.max_output // 3, "summary": min(200, self.max_output // 5),
               "stop": 0}[self.mode]
        return max(0, min(cap, self.left))

    def check(self, prompt: str) -> int:
        """Returns the output cap for this prompt, or raises if the call cannot fit in what is left."""
        if self.mode == "stop":
            raise BudgetExceeded("budget nearly used up: stop and ask a person")
        need = estimate_tokens(prompt)
        cap = min(self.output_cap(), self.left - need)
        if cap <= 0:
            raise BudgetExceeded(f"prompt of about {need} tokens does not fit in the {self.left} left")
        return cap

    def record(self, agent: str, tokens_in: int, tokens_out: int, note: str = "") -> dict:
        """Records a finished call with the provider's real token counts."""
        if tokens_in < 0 or tokens_out < 0:
            raise ValueError("token counts cannot be negative")
        mode = self.mode
        self.used += tokens_in + tokens_out
        row = {"n": len(self.ledger) + 1, "agent": agent, "mode": mode, "in": tokens_in, "out": tokens_out,
               "used": self.used, "left": self.left, "cost_gbp": round(self.price.cost(tokens_in, tokens_out), 6),
               "note": note}
        self.ledger.append(row)
        return row

    def instruction(self) -> str:
        """A line for the system prompt that tells the model how to answer in the current mode."""
        return {"full": "",
                "concise": "Answer briefly: the essentials only, no examples.",
                "summary": "Give only a one-paragraph summary of what is known so far, then stop.",
                "stop": ""}[self.mode]

    def spent(self) -> float:
        return round(sum(r["cost_gbp"] for r in self.ledger), 6)
