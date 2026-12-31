from datetime import date
from types import SimpleNamespace

import pytest

from mizan import plan
from mizan.budget import Price
from mizan.cli import main
from mizan.more import Ledger


def _ledger(tmp_path):
    led = Ledger(tmp_path / "m.db")
    led.set_budget("sales", 100)
    for d in range(1, 11):                               # £5 a day for the first 10 days of December
        led.record("sales", "a", "m", 10, 10, 5.0, at=f"2026-12-{d:02d}T10:00:00+00:00")
    return led


def test_forecast(tmp_path):
    f = plan.forecast(_ledger(tmp_path), "sales", date(2026, 12, 10))
    assert f["spent"] == 50 and f["daily_pace"] == 5 and f["projected"] == 155
    assert f["projected_pct"] == 155 and f["runs_out"] == "2026-12-21"
    quiet = plan.forecast(Ledger(tmp_path / "e.db"), "none", date(2026, 12, 10))
    assert quiet["projected"] == 0 and quiet["runs_out"] is None


def test_waste():
    para = "Always answer in British English and cite the source document for every figure you give."
    prompt = f"You are a helpful assistant.\n\n{para}\n\n{para}\n\nData: {'QUJD' * 80}\n\n\n\n\n" + " " * 60
    r = plan.waste(prompt, calls_per_month=100_000, price=Price(2.0, 0))
    kinds = {f["kind"] for f in r["findings"]}
    assert {"repeated paragraph", "encoded data", "boilerplate", "extra whitespace"} <= kinds
    assert 0 < r["wasted_tokens"] <= r["tokens"] and r["wasted_per_month_gbp"] > 0
    assert plan.waste("Summarise the attached invoice in two lines.")["wasted_tokens"] == 0


def test_langchain_callback(tmp_path):
    led = Ledger(tmp_path / "m.db")
    cb = plan.LangChainCallback(led, "ops", "triage", Price(1e6, 2e6))
    cb.on_llm_end(SimpleNamespace(llm_output={"token_usage": {"prompt_tokens": 3, "completion_tokens": 2},
                                              "model_name": "gpt-x"}, generations=[]))
    msg = SimpleNamespace(usage_metadata={"input_tokens": 5, "output_tokens": 1})
    cb.on_llm_end(SimpleNamespace(llm_output=None, generations=[[SimpleNamespace(message=msg, text="ok")]]))
    cb.on_chain_start({}, {})                            # other hooks are accepted and ignored
    rows = led.db.execute("select model, t_in, t_out, cost from calls order by rowid").fetchall()
    assert rows == [("gpt-x", 3, 2, 7.0), ("langchain", 5, 1, 7.0)]


def test_llamaindex(tmp_path):
    led = Ledger(tmp_path / "m.db")
    resp = SimpleNamespace(raw={"model": "qwen2.5:7b", "prompt_eval_count": 40, "eval_count": 12}, text="hi")
    assert plan.record_llamaindex(led, "ops", "rag", Price(), resp)["tokens_in"] == 40


def test_settings(tmp_path):
    led = Ledger(tmp_path / "m.db")
    assert "£250.00" in plan.apply_setting(led, {"team": "support", "monthly": "250", "alerts": "80,50"})
    assert led.db.execute("select alerts from budgets").fetchone()[0] == "[50, 80]"
    for bad in ({"team": "<x>", "monthly": "1"}, {"team": "a", "monthly": "-1"}, {"team": "a", "monthly": "1",
                                                                                   "alerts": "0"}):
        with pytest.raises(ValueError):
            plan.apply_setting(led, bad)
    page = plan.settings_page(led, "tok")
    assert "support" in page and "value='tok'" in page


def test_cli(tmp_path, capsys):
    p = tmp_path / "p.txt"
    p.write_text("You are a helpful assistant. Think step by step.")
    assert main(["waste", str(p)]) == 0
    assert "boilerplate" in capsys.readouterr().out
    _ledger(tmp_path)
    assert main(["forecast", "--db", str(tmp_path / "m.db")]) == 0
    assert "sales" in capsys.readouterr().out


def test_savings_small():
    from mizan import savings

    rows = savings.benchmark(n=120, repeats=(0.0, 0.3), seeds=(1, 2))
    summ = {(s["repeat"], s["policy"]): s for s in savings.summarise(rows)}
    assert summ[(0.0, "strongest")]["saving_pct"] == 0
    assert summ[(0.0, "cache")]["saving_pct"] == pytest.approx(0, abs=0.5)   # nothing repeats, nothing cached
    assert summ[(0.3, "cache")]["saving_pct"] > 10
    assert summ[(0.3, "all")]["saving_pct"] > summ[(0.3, "routing")]["saving_pct"] > 0
    hard = [r for r in rows if r["policy"] == "routing"]
    assert all(r["large"] > 0 for r in hard)                 # hard requests still go to the strongest model


def test_savings_templates_have_the_intended_difficulty():
    from mizan import savings
    from mizan.more import difficulty

    for level, templates in savings.LEVELS.items():
        assert all(difficulty(t.format(n=7)) == level for t in templates)
