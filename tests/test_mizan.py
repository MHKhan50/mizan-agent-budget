import json

import numpy as np
import pytest

from mizan import RULES, Budget, BudgetExceeded, Price, Request, allocate, auction_prices, estimate_tokens, jain
from mizan.adapter import BudgetedChat
from mizan.cli import main
from mizan.study import run, score


def test_estimate_tokens_counts_urdu_script_heavier():
    assert estimate_tokens("") == 0 and estimate_tokens("a") == 1
    assert estimate_tokens("x" * 400) == 100
    assert estimate_tokens("ب" * 400) == 200


def test_modes_step_down_and_output_cap_shrinks():
    b = Budget(limit=10_000, max_output=900)
    seen = []
    for _ in range(12):
        seen.append((b.mode, b.output_cap()))
        if b.mode == "stop":
            break
        b.record("writer", 600, 300)
    modes = [m for m, _ in seen]
    assert modes[0] == "full" and "concise" in modes and "summary" in modes and modes[-1] == "stop"
    assert modes == sorted(modes, key=["full", "concise", "summary", "stop"].index)   # never steps back up
    caps = dict(seen)
    assert caps["full"] == 900 and caps["concise"] == 300 and caps["summary"] == 180 and caps["stop"] == 0


def test_a_call_that_would_overrun_is_refused_before_it_is_sent():
    b = Budget(limit=1000)
    b.record("a", 900, 50)              # 50 left
    with pytest.raises(BudgetExceeded):
        b.check("x" * 400)              # about 100 tokens of prompt
    b2 = Budget(limit=1000)
    b2.record("a", 990, 0)
    with pytest.raises(BudgetExceeded, match="stop"):
        b2.check("hi")


def test_ledger_and_cost():
    b = Budget(limit=100_000, price=Price(input_per_m=2.0, output_per_m=8.0))
    row = b.record("planner", 10_000, 2_000, "plan")
    assert row["cost_gbp"] == pytest.approx(0.036) and b.spent() == pytest.approx(0.036) and b.left == 88_000


def test_bad_thresholds():
    with pytest.raises(ValueError):
        Budget(limit=10, concise_below=0.1, summary_below=0.2)


@pytest.mark.parametrize("rule", RULES)
def test_rule_properties(rule):
    rng = np.random.default_rng(3)
    for _ in range(200):
        reqs = [Request(f"a{i}", float(rng.integers(0, 5000)), float(rng.random() * 3), 0.0) for i in range(6)]
        cap = float(rng.integers(0, 20000))
        got = allocate(cap, reqs, rule)
        assert all(-1e-9 <= got[r.agent] <= r.need + 1e-9 for r in reqs)
        assert sum(got.values()) <= cap + 1e-6
        if sum(r.need for r in reqs) <= cap:
            assert all(abs(got[r.agent] - r.need) < 1e-9 for r in reqs)


def test_maxmin_example():
    reqs = [Request("a", 100), Request("b", 500), Request("c", 1000)]
    assert allocate(900, reqs, "maxmin") == {"a": 100, "b": 400, "c": 400}
    assert allocate(900, reqs, "equal") == {"a": 100, "b": 300, "c": 300}      # a's leftover is not passed on


def test_shortest_and_value_give_whole_requests_only():
    reqs = [Request("a", 300, 1), Request("b", 500, 10), Request("c", 400, 2)]
    assert allocate(800, reqs, "shortest") == {"a": 300, "b": 0.0, "c": 400}
    assert allocate(800, reqs, "value") == {"a": 300, "b": 500, "c": 0.0}       # b first, then a fits, c does not


def test_minimums_are_met_first():
    reqs = [Request("checker", 1000, 0.1, minimum=300), Request("writer", 2000, 10)]
    got = allocate(1500, reqs, "value")
    assert got["checker"] >= 300 and got["writer"] == 0.0       # writer's 2000 does not fit in the 1200 left


def test_auction_price_is_best_losing_bid():
    reqs = [Request("a", 100, 5.0), Request("b", 100, 3.0), Request("c", 100, 1.0)]
    assert allocate(200, reqs, "auction") == {"a": 100, "b": 100, "c": 0.0}
    assert auction_prices(200, reqs) == {"a": 0.01, "b": 0.01, "c": 0.0}


def test_jain():
    assert jain([1, 1, 1]) == 1.0 and jain([1, 0, 0]) == pytest.approx(1 / 3)


def test_bad_requests():
    with pytest.raises(ValueError):
        Request("a", 10, minimum=20)
    with pytest.raises(ValueError):
        allocate(10, [Request("a", 1), Request("a", 2)])


class FakeClient:
    def __init__(self):
        self.calls = []
        self.last_usage = None

    def chat(self, system, user, max_tokens=900):
        self.calls.append((system, max_tokens))
        self.last_usage = {"prompt_eval_count": 400, "eval_count": 200}
        return "ok"


def test_adapter_uses_cap_mode_and_real_counts():
    c = FakeClient()
    chat = BudgetedChat(c, Budget(limit=1900, max_output=900), agent="writer")
    chat.chat("You are a writer.", "Write.")
    chat.chat("You are a writer.", "Write.")
    assert c.calls[0][1] == 900 and chat.budget.used == 1200
    chat.chat("You are a writer.", "Write.")                    # 37% left: concise
    assert "briefly" in c.calls[2][0] and c.calls[2][1] == 300


def test_study_is_seeded_and_scores_add_up():
    a = run(rounds=50, boots=20)
    b = run(rounds=50, boots=20)
    assert a == b
    s = score(1000, [Request("x", 600, 1), Request("y", 600, 1)], "maxmin")
    assert s["value_done"] == 0 and s["wasted"] == 1.0 and s["fairness"] == 1.0


def test_cli_allocate(tmp_path, capsys):
    f = tmp_path / "r.json"
    f.write_text(json.dumps([{"agent": "planner", "need": 4000}, {"agent": "writer", "need": 8000}]))
    assert main(["allocate", str(f), "--capacity", "6000"]) == 0
    out = capsys.readouterr().out
    assert "gets      3,000" in out and "total 6,000 of 6,000" in out
