"""Savings benchmark: how much routing, caching and prompt trimming save, through the real Gateway.

A synthetic month of agent requests (easy, medium and hard prompts in fixed shares, a share of exact repeats, and a
system prompt with waste in it) is sent through `Gateway` four ways: always the strongest model, routing only,
cache only, and routing with the cache and a trimmed system prompt. The models are stand-ins with fixed prices, so
the result is the cost effect of the policies, not of any provider's real prices or answer quality. Routing never
sends a hard request to a weaker model, so the saving comes only from easy and medium requests and from repeats.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .budget import Price, estimate_tokens
from .more import Cache, Gateway, Ledger, Route

PRICES = {"small": Price(0.10, 0.40), "medium": Price(0.60, 2.40), "large": Price(2.50, 10.0)}  # £ per million
TIERS = {"small": 0, "medium": 1, "large": 2}

SYSTEM_WASTEFUL = ("You are a helpful assistant. It is very important that you answer well.\n\n"
                   + "Answer in British English, cite the source of every figure and keep answers short. " * 3
                   + "\n\n" + "Example record: " + json.dumps([{"id": i, "status": "open", "owner": "team"}
                                                              for i in range(30)]))
SYSTEM_TRIMMED = "Answer in British English, cite the source of every figure and keep answers short."

EASY = ["What is the status of order {n}?", "Translate 'delivery tomorrow' for customer {n}.",
        "Give the opening hours for branch {n}."]
MEDIUM = ["Compare the two delivery quotes for order {n} and say which is cheaper.",
          "Plan the follow-up emails for supplier {n} about the late invoice."]
HARD = ["Analyse why this refund query for shop {n} is slow and refactor it:\n```sql\nSELECT * FROM refunds r "
        "JOIN orders o ON o.id = r.order_id WHERE r.shop = {n};\n```",
        "Review this contract clause for client {n} and explain why it is risky:\n```\ndef clause(): ...\n```"]
LEVELS = {0: EASY, 1: MEDIUM, 2: HARD}


class StandIn:
    """A model stand-in: a fixed-length answer and real-looking token counts."""

    def __init__(self, name: str):
        self.name, self.last_usage = name, {}

    def chat(self, system: str, user: str, max_tokens: int = 512) -> str:
        reply = f"[{self.name}] " + "answer " * min(max_tokens, 120)
        self.last_usage = {"prompt_eval_count": estimate_tokens(system + "\n" + user),
                           "eval_count": estimate_tokens(reply)}
        return reply


def workload(n: int, repeat: float, rng: np.random.Generator) -> list[str]:
    out: list[str] = []
    for i in range(n):
        if out and rng.random() < repeat:
            out.append(out[int(rng.integers(len(out)))])
            continue
        pool = rng.choice(3, p=[0.55, 0.30, 0.15])
        tmpl = [EASY, MEDIUM, HARD][pool]
        out.append(tmpl[int(rng.integers(len(tmpl)))].format(n=i))
    return out


def run_policy(prompts: list[str], policy: str) -> dict:
    routes = ([Route("large", 2, PRICES["large"])] if policy in ("strongest", "cache")
              else [Route(m, TIERS[m], PRICES[m]) for m in PRICES])
    led = Ledger(":memory:")
    gw = Gateway({m: StandIn(m) for m in PRICES}, routes, led,
                 Cache(":memory:") if policy in ("cache", "all") else None)
    system = SYSTEM_TRIMMED if policy == "all" else SYSTEM_WASTEFUL
    used = dict.fromkeys(PRICES, 0)
    for p in prompts:
        r = gw.chat("team", "agent", system, p, max_tokens=200)
        used[r["model"]] += not r["cached"]
    cost = led.db.execute("select sum(cost), sum(cached) from calls").fetchone()
    return {"policy": policy, "cost": float(cost[0] or 0), "cache_hits": int(cost[1] or 0), **used}


POLICIES = ["strongest", "routing", "cache", "all"]


def benchmark(n: int = 2000, repeats=(0.0, 0.1, 0.2, 0.3, 0.4), seeds=(1, 2, 3, 4, 5)) -> list[dict]:
    rows = []
    for rep in repeats:
        for s in seeds:
            prompts = workload(n, rep, np.random.default_rng(s))
            base = None
            for pol in POLICIES:
                r = run_policy(prompts, pol)
                base = base if base is not None else r["cost"]
                rows.append({"repeat": rep, "seed": s, **r, "cost_per_1000": round(1000 * r["cost"] / n, 4),
                             "saving_pct": round(100 * (1 - r["cost"] / base), 2) if base else 0.0})
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    out = []
    for rep in sorted({r["repeat"] for r in rows}):
        for pol in POLICIES:
            v = np.array([r["saving_pct"] for r in rows if r["repeat"] == rep and r["policy"] == pol])
            c = np.array([r["cost_per_1000"] for r in rows if r["repeat"] == rep and r["policy"] == pol])
            out.append({"repeat": rep, "policy": pol, "saving_pct": round(float(v.mean()), 1),
                        "saving_sd": round(float(v.std(ddof=1)), 2) if len(v) > 1 else 0.0,
                        "cost_per_1000": round(float(c.mean()), 4)})
    return out


def save(rows: list[dict], out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "savings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = summarise(rows)
    (out / "savings_summary.json").write_text(json.dumps(summ, indent=1))
    return summ


def figure(summ: list[dict], path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = {"strongest": "#D62828", "routing": "#F2B705", "cache": "#5BAE5B", "all": "#1F5AA6"}
    label = {"strongest": "Always the strongest model", "routing": "Routing by difficulty",
             "cache": "Exact-match cache", "all": "Routing + cache + trimmed prompt"}
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for pol in POLICIES:
        pts = [s for s in summ if s["policy"] == pol]
        ax.plot([100 * p["repeat"] for p in pts], [p["cost_per_1000"] for p in pts], marker="o", ms=4,
                color=colour[pol], label=label[pol], lw=2)
    ax.set_xlabel("Requests that repeat an earlier one (%)")
    ax.set_ylabel("Cost per 1,000 requests (£, stand-in prices)")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
