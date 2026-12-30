"""Sharing one budget (tokens, GPU minutes, API calls) between several agents that each ask for a share.

Each agent sends a request: how much it needs, how much the task is worth, and an optional guaranteed minimum.
The allocator decides how much each one gets. Every rule keeps these properties, which the tests check:

1. nobody gets more than it asked for;
2. the total never exceeds the capacity;
3. if everything requested fits, everyone gets everything.

Rules:

    equal         capacity / n for everyone, capped at each request; what a small request leaves is not passed on
    proportional  in proportion to what was asked for
    maxmin        max-min fair ("water-filling"): small requests are met in full, the rest split evenly
    shortest      smallest requests first, each in full: finishes the most tasks
    value         highest value per token first, each in full, after each agent's guaranteed minimum
    auction       agents bid value per token; the allocation is the same as `value` when bids are honest, and
                  each winner pays the best losing bid per token (a uniform-price auction, see auction_prices)
"""
from __future__ import annotations

from dataclasses import dataclass

RULES = ("equal", "proportional", "maxmin", "shortest", "value", "auction")


@dataclass(frozen=True)
class Request:
    agent: str
    need: float              # amount asked for
    value: float = 1.0       # what finishing the task is worth (any unit, used by value and auction)
    minimum: float = 0.0     # guaranteed share, if capacity allows

    def __post_init__(self):
        if self.need < 0 or self.minimum < 0 or self.value < 0:
            raise ValueError(f"{self.agent}: need, minimum and value must not be negative")
        if self.minimum > self.need:
            raise ValueError(f"{self.agent}: minimum cannot exceed need")


def _maxmin(cap: float, needs: dict[str, float]) -> dict[str, float]:
    out = dict.fromkeys(needs, 0.0)
    left, open_ = cap, {a for a, n in needs.items() if n > 0}
    while open_ and left > 1e-12:
        share = left / len(open_)
        done = {a for a in open_ if needs[a] - out[a] <= share + 1e-12}
        if done:
            for a in done:
                left -= needs[a] - out[a]
                out[a] = needs[a]
            open_ -= done
        else:
            for a in open_:
                out[a] += share
            left = 0.0
    return out


def allocate(capacity: float, requests: list[Request], rule: str = "maxmin") -> dict[str, float]:
    if capacity < 0:
        raise ValueError("capacity must not be negative")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {', '.join(RULES)}")
    if len({r.agent for r in requests}) != len(requests):
        raise ValueError("each agent may send one request")
    needs = {r.agent: r.need for r in requests}
    total = sum(needs.values())
    if total <= capacity:
        return dict(needs)
    if rule == "equal":
        share = capacity / len(needs)
        return {a: min(n, share) for a, n in needs.items()}
    if rule == "shortest":
        out, left = dict.fromkeys(needs, 0.0), capacity
        for a, n in sorted(needs.items(), key=lambda x: (x[1], x[0])):
            if n <= left + 1e-12:
                out[a], left = n, left - n
        return out
    if rule == "maxmin":
        return _maxmin(capacity, needs)
    if rule == "proportional":
        return {a: capacity * n / total for a, n in needs.items()}
    # value and auction: guaranteed minimums first (scaled down if they alone exceed capacity)
    mins = {r.agent: r.minimum for r in requests}
    msum = sum(mins.values())
    if msum >= capacity:
        return {a: capacity * m / msum if msum else 0.0 for a, m in mins.items()}
    out, left = dict(mins), capacity - msum
    density = {r.agent: (r.value / r.need if r.need else 0.0) for r in requests}
    for r in sorted(requests, key=lambda r: (-density[r.agent], r.agent)):
        rest = r.need - out[r.agent]
        if rest <= left + 1e-12:            # only whole requests: a cut-off share would be wasted
            out[r.agent] += rest
            left -= rest
    return out


def auction_prices(capacity: float, requests: list[Request]) -> dict[str, float]:
    """Price per unit each winner pays in the uniform-price auction: the value per unit of the best request that was
    not served in full (zero if everyone was served)."""
    alloc = allocate(capacity, requests, "auction")
    unserved = [r.value / r.need for r in requests if r.need and alloc[r.agent] < r.need - 1e-9]
    clearing = max(unserved) if unserved else 0.0
    return {a: (clearing if q > 0 else 0.0) for a, q in alloc.items()}


def jain(shares: list[float]) -> float:
    """Jain's fairness index on the share of each request met: 1 is perfectly even, 1/n is one agent getting all."""
    if not shares:
        return 1.0
    s, s2 = sum(shares), sum(x * x for x in shares)
    return 1.0 if s2 == 0 else s * s / (len(shares) * s2)
