import io
import json
import time
from pathlib import Path

import pytest

from mizan import BudgetExceeded, Price, Request, more
from mizan.cli import main

EX = Path(__file__).resolve().parents[1] / "examples"


class Fake:
    def __init__(self, reply="ok", t_in=100, t_out=50):
        self.reply, self.t, self.calls = reply, (t_in, t_out), 0
        self.last_usage = {}

    def chat(self, system, user, max_tokens=512):
        self.calls += 1
        self.last_usage = {"prompt_eval_count": self.t[0], "eval_count": self.t[1]}
        return self.reply


def test_limits_money_time_calls():
    lim = more.Limits(money=0.01, calls=2, price=Price(10, 30))
    lim.check("hi", 100)
    lim.record(100, 100)
    lim.record(10, 10)
    with pytest.raises(BudgetExceeded, match="call limit"):
        lim.check("hi", 10)
    m = more.Limits(money=0.001, price=Price(10, 30))
    with pytest.raises(BudgetExceeded, match="money"):
        m.check("x" * 400, 1000)
    t = more.Limits(seconds=0.0, started=time.monotonic() - 1)
    with pytest.raises(BudgetExceeded, match="time"):
        t.check("x", 1)


def test_pool_priorities_and_give_back():
    pool = more.Pool(1000)
    got = pool.lease([Request("a", 800, value=3), Request("b", 800, value=1)])
    assert got["a"] > got["b"] and pool.free == pytest.approx(1000 - sum(got.values()))
    back = pool.give_back("a", 100)
    assert back == pytest.approx(got["a"] - 100) and pool.free > 0


def test_cache(tmp_path):
    c = more.Cache(tmp_path / "c.db")
    k = c.key("m", "s", "u", 10)
    assert c.get(k) is None
    c.put(k, "answer", 30, 5)
    assert c.get(k) == "answer" and c.hits == 1 and c.saved_tokens == 35
    old = more.Cache(tmp_path / "c.db", ttl=-1)
    assert old.get(k) is None


def test_routing_and_compression():
    assert more.difficulty("hi") == 0
    assert more.difficulty("Please refactor this:\n```python\ndef f(): pass\n```") == 2
    rs = [more.Route("small", 0), more.Route("mid", 1, Price(0.1, 0.4)), more.Route("big", 2, Price(2, 8))]
    assert [r.model for r in more.route("hi", rs)] == ["small", "mid", "big"]
    assert [r.model for r in more.route("refactor ```def f```", rs)] == ["big"]
    msgs = [{"role": "system", "content": "be kind"}] + [
        {"role": "user" if i % 2 else "assistant", "content": f"turn {i} " + "word " * 200} for i in range(12)]
    out = more.compress(msgs, 600)
    assert out[0]["content"] == "be kind" and "left out" in out[1]["content"]
    assert sum(more.estimate_tokens(m["content"]) for m in out) <= 600 + 260
    assert out[-1]["content"].startswith("turn 11")


def test_ledger_alerts_bills(tmp_path):
    seen = []
    led = more.Ledger(tmp_path / "l.db", alert=lambda team, level, text: seen.append(level))
    led.set_budget("shop", 1.0)
    for ok in (True, True, False):
        led.record("shop", "writer", "m1", 1000, 500, 0.3, ok)
    led.record("shop", "writer", "m1", 0, 0, 0.0, cached=True)
    assert seen == [50, 80] and led.left("shop") == pytest.approx(0.1)
    led.record("shop", "reader", "m2", 10, 10, 0.2)
    assert seen == [50, 80, 100]
    s = led.summary(by="agent")[0]
    assert s["agent"] == "writer" and s["success_rate"] == 0.667 and s["cost_per_success"] == 0.45
    assert s["cache_hits"] == 1
    month = led.daily()[0][0][:7]
    bill = led.bill("shop", month, 0.2)
    assert "| writer | m1 | 4 |" in bill and "£1.32" in bill
    assert "Agent spend" in more.dashboard(led, month)


def test_gateway_cache_fallback_and_team_budget(tmp_path):
    led = more.Ledger(tmp_path / "l.db")
    small, big = Fake("bad"), Fake("good")
    gw = more.Gateway({"small": small, "big": big}, [more.Route("small", 1), more.Route("big", 2, Price(1, 1))],
                      led, more.Cache())
    r = gw.chat("t", "a", "sys", "hello", check=lambda x: x == "good")
    assert r["model"] == "big" and r["tried"] == [("small", "answer failed the check")]
    r2 = gw.chat("t", "a", "sys", "hello", check=lambda x: x == "good")
    assert r2["cached"] is False or r2["model"] == "big"
    led.set_budget("poor", 0.0)
    with pytest.raises(BudgetExceeded, match="no budget"):
        gw.chat("poor", "a", "s", "u")


def test_adapters_parse_usage():
    class R:
        def __init__(self, d):
            self.d = d

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(self.d).encode()
    o = more.OpenAICompatible("m", opener=lambda req, timeout=0: R(
        {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}))
    assert o.chat("s", "u") == "hi" and o.last_usage == {"prompt_eval_count": 7, "eval_count": 2}
    m = more.MessagesAPI("m", opener=lambda req, timeout=0: R(
        {"content": [{"type": "text", "text": "yo"}], "usage": {"input_tokens": 5, "output_tokens": 1}}))
    assert m.chat("s", "u") == "yo" and m.last_usage["prompt_eval_count"] == 5
    ol = more.OllamaChat("m", opener=lambda req, timeout=0: R(
        {"message": {"content": "ok"}, "prompt_eval_count": 3, "eval_count": 1}))
    assert ol.chat("s", "u") == "ok"


def test_proxy_handler(tmp_path):
    led = more.Ledger(tmp_path / "l.db")
    gw = more.Gateway({"m": Fake("pong")}, [more.Route("m", 2)], led)
    H = more.proxy_handler(gw, "secret")

    def call(token, body):
        raw = json.dumps(body).encode()
        h = H.__new__(H)
        h.path = "/v1/chat/completions"
        h.headers = {"Authorization": f"Bearer {token}", "Content-Length": str(len(raw)), "X-Team": "t"}
        h.rfile, h.wfile = io.BytesIO(raw), io.BytesIO()
        h.requestline, h.request_version, h.command = "POST", "HTTP/1.1", "POST"
        h.do_POST()
        return h.wfile.getvalue().decode()
    assert "401" in call("wrong", {})
    out = call("secret", {"messages": [{"role": "user", "content": "ping"}]})
    assert "200" in out and "pong" in out and led.summary()[0]["calls"] == 1


def test_cli(tmp_path, capsys):
    db = str(tmp_path / "m.db")
    assert main(["budget", "shop", "5", "--db", db]) == 0
    assert main(["spend", "--db", db]) == 0
    assert main(["dashboard", "--db", db, "--out", str(tmp_path)]) == 0
    assert main(["route", "refactor ```def f```", "--config", str(EX / "mizan.json")]) == 0
    assert "large-model" in capsys.readouterr().out
    chat = tmp_path / "c.json"
    chat.write_text(json.dumps([{"role": "user", "content": "a " * 3000}, {"role": "user", "content": "b"}]))
    assert main(["compress", str(chat), "--tokens", "100"]) == 0
