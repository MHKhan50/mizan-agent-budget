"""How should a fixed token budget be shared between agents? A simulation study of the five allocation rules.

Each round, n agents (a planner, researchers, a writer, a checker...) ask for tokens to finish one task each. Tasks
differ in what they need (log-normal, a few long tasks and many short ones) and in what they are worth. Capacity is
set as a share of total demand (the "scarcity" axis: 1.0 means everything fits).

Two utility models, because what a partial share is worth decides which rule wins:

    all-or-nothing  a task counts only with its full need (a cut-off answer is useless)
    graded          a task earns nothing below half its need and rises linearly to full value at its full need
                    (a shorter answer still helps)

The auction rule is left out of the study: with honest bids it allocates exactly like `value`.

Measured per rule and scarcity level, over many random rounds (seeded, 95% bootstrap intervals over rounds):

    value done     share of the round's total task value that was finished
    tasks done     share of tasks finished
    wasted         share of the budget given to tasks that could not finish
    fairness       Jain's index on the share of each request met
    starved        share of agents that got nothing
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .allocate import Request, allocate, jain

STUDY_RULES = ("equal", "proportional", "maxmin", "shortest", "value")


def round_requests(rng: np.random.Generator, n: int) -> list[Request]:
    need = np.clip(rng.lognormal(mean=7.0, sigma=0.8, size=n), 200, 20_000)      # median about 1,100 tokens
    value = rng.gamma(shape=2.0, scale=1.0, size=n) * (0.5 + need / need.mean()) # longer tasks tend to matter more
    return [Request(f"a{i}", float(need[i]), float(value[i]), 0.0) for i in range(n)]


def graded(share: float) -> float:
    return float(np.clip((share - 0.5) / 0.5, 0.0, 1.0))


def score(cap: float, reqs: list[Request], rule: str) -> dict[str, float]:
    got = allocate(cap, reqs, rule)
    done = [got[r.agent] >= r.need - 1e-6 for r in reqs]
    tv = sum(r.value for r in reqs)
    wasted = sum(got[r.agent] for r, d in zip(reqs, done, strict=True) if not d)
    return {"value_done": sum(r.value for r, d in zip(reqs, done, strict=True) if d) / tv,
            "value_graded": sum(r.value * graded(got[r.agent] / r.need) for r in reqs) / tv,
            "tasks_done": float(np.mean(done)),
            "wasted": wasted / cap if cap else 0.0,
            "fairness": jain([got[r.agent] / r.need for r in reqs]),
            "starved": float(np.mean([got[r.agent] <= 1e-9 for r in reqs]))}


def run(rounds: int = 2000, agents: int = 8, scarcity=(0.3, 0.5, 0.7, 0.9, 1.0), seed: int = 17,
        boots: int = 1000) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    bank = [round_requests(rng, agents) for _ in range(rounds)]
    for s in scarcity:
        per = {rule: [] for rule in STUDY_RULES}
        for reqs in bank:
            cap = s * sum(r.need for r in reqs)
            for rule in STUDY_RULES:
                per[rule].append(score(cap, reqs, rule))
        brng = np.random.default_rng(seed + int(s * 100))
        for rule in STUDY_RULES:
            for metric in per[rule][0]:
                x = np.array([d[metric] for d in per[rule]])
                means = [x[brng.integers(0, len(x), len(x))].mean() for _ in range(boots)]
                lo, hi = np.percentile(means, [2.5, 97.5])
                rows.append({"scarcity": s, "rule": rule, "metric": metric, "mean": float(x.mean()),
                             "lo": float(lo), "hi": float(hi)})
    return rows


def save(rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "study.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "study.json").write_text(json.dumps(rows, indent=1))


def figures(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = {"equal": "#A9C4E8", "proportional": "#F2B705", "maxmin": "#1F5AA6", "shortest": "#D62828",
              "value": "#5BAE5B"}
    style = {"equal": ":", "proportional": "-", "maxmin": "--", "shortest": "-.", "value": "-"}
    label = {"equal": "equal split (no passing on)", "proportional": "proportional to need",
             "maxmin": "max-min fair", "shortest": "shortest first", "value": "value per token first"}
    metrics = [("value_done", "value finished (all-or-nothing)"), ("value_graded", "value earned (graded)"),
               ("wasted", "budget on unfinished tasks"), ("fairness", "fairness (Jain, share met)")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, (m, title) in zip(axes, metrics, strict=True):
        for rule in STUDY_RULES:
            pts = sorted((r["scarcity"], r["mean"], r["lo"], r["hi"]) for r in rows
                         if r["rule"] == rule and r["metric"] == m)
            s = [p[0] for p in pts]
            ax.plot(s, [p[1] for p in pts], style[rule], color=colour[rule], marker="o", ms=3.5, label=label[rule])
            ax.fill_between(s, [p[2] for p in pts], [p[3] for p in pts], color=colour[rule], alpha=0.15, lw=0)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("capacity as a share of total demand", fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Sharing one token budget between 8 agents: 2,000 random rounds per point, 95% bootstrap bands",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "allocation_rules.png", dpi=180)
