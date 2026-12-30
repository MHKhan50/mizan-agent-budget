"""Puts a budget around any chat client with the shape `chat(system, user, max_tokens=...) -> str`, such as the
Ollama clients in MUAVİN and MİMAR. Every call is checked first, the output cap and the mode instruction come from
the budget, and the real token counts are recorded when the client reports them (Ollama's `prompt_eval_count` and
`eval_count`); otherwise the counts are estimated from the text.
"""
from __future__ import annotations

from typing import Protocol

from .budget import Budget, estimate_tokens


class ChatClient(Protocol):
    def chat(self, system: str, user: str, max_tokens: int = ...) -> str: ...


class BudgetedChat:
    def __init__(self, client: ChatClient, budget: Budget, agent: str = "agent"):
        self.client, self.budget, self.agent = client, budget, agent

    def chat(self, system: str, user: str, **kw) -> str:
        extra = self.budget.instruction()
        system = f"{system}\n{extra}".strip() if extra else system
        cap = self.budget.check(system + "\n" + user)
        kw["max_tokens"] = min(cap, kw.get("max_tokens", cap))
        reply = self.client.chat(system, user, **kw)
        usage = getattr(self.client, "last_usage", None) or {}
        t_in = usage.get("prompt_eval_count", estimate_tokens(system + "\n" + user))
        t_out = usage.get("eval_count", estimate_tokens(reply))
        self.budget.record(self.agent, t_in, t_out)
        return reply
