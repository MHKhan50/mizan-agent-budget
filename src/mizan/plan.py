"""Month-end forecasts, wasteful prompt parts, framework adapters and a budget settings page.

* forecast: where each team's spend will land at the end of the month, from the month so far and the last 7 days,
  and the day the budget runs out at the current pace.
* waste: parts of a prompt that cost tokens on every call without helping (repeated lines and paragraphs, pasted
  data blobs, boilerplate, long whitespace), with the tokens each part costs.
* LangChain and LlamaIndex: callbacks that record each call's real token counts in the ledger, without importing
  either framework (they follow the frameworks' callback shapes).
* settings: a page on this computer to set and change the teams' monthly budgets and alert levels.
"""

from __future__ import annotations

import calendar
import html
import json
import re
import secrets
from collections import Counter
from datetime import date, datetime, timedelta, timezone

from .budget import Price, estimate_tokens
from .more import Ledger


# --------------------------------------------------------------------------------------------- forecast
def forecast(ledger: Ledger, team: str, today: date | None = None) -> dict:
    today = today or datetime.now(timezone.utc).date()
    month = today.strftime("%Y-%m")
    days_in = calendar.monthrange(today.year, today.month)[1]
    rows = ledger.db.execute("select substr(at,1,10), sum(cost) from calls where team=? and substr(at,1,7)=? "
                             "and substr(at,1,10)<=? group by 1", (team, month, today.isoformat())).fetchall()
    by_day = dict(rows)
    spent = sum(by_day.values())
    elapsed = today.day
    month_rate = spent / elapsed
    week = [by_day.get((today - timedelta(days=i)).isoformat(), 0.0) for i in range(min(7, elapsed))]
    week_rate = sum(week) / len(week)
    rate = 0.5 * month_rate + 0.5 * week_rate              # recent pace counts as much as the month so far
    left_days = days_in - elapsed
    projected = spent + rate * left_days
    b = ledger.db.execute("select monthly from budgets where team=?", (team,)).fetchone()
    budget = b[0] if b else None
    out = {"team": team, "month": month, "spent": round(spent, 4), "daily_pace": round(rate, 4),
           "projected": round(projected, 2), "budget": budget, "projected_pct": None, "runs_out": None,
           "low": round(spent + min(month_rate, week_rate) * left_days, 2),
           "high": round(spent + max(month_rate, week_rate) * left_days, 2)}
    if budget:
        out["projected_pct"] = round(100 * projected / budget, 1)
        if spent >= budget:
            out["runs_out"] = "already over"
        elif rate > 0 and projected > budget:
            out["runs_out"] = (today + timedelta(days=int((budget - spent) / rate) + 1)).isoformat()
    return out


# ------------------------------------------------------------------------------------------------ waste
BOILERPLATE = [r"\byou are a helpful assistant\b", r"\bas an ai( language model)?\b",
               r"\bplease (make sure|ensure) (to|that)\b", r"\bit is (very|extremely) important that\b",
               r"\bdo not hallucinate\b", r"\bthink step by step\b"]


def waste(prompt: str, calls_per_month: int = 0, price: Price | None = None) -> dict:
    """Wasteful parts of one prompt (usually the system prompt sent with every call)."""
    total = estimate_tokens(prompt)
    finds: list[dict] = []

    paras = [p.strip() for p in re.split(r"\n\s*\n", prompt) if len(p.strip()) > 40]
    for p, n in Counter(paras).items():
        if n > 1:
            finds.append({"kind": "repeated paragraph", "tokens": estimate_tokens(p) * (n - 1),
                          "text": p[:80], "fix": f"appears {n} times; keep one"})
    lines = [ln.strip() for ln in prompt.splitlines() if len(ln.strip()) > 15]
    in_paras = {ln for p, n in Counter(paras).items() if n > 1 for ln in p.splitlines()}
    for ln, n in Counter(lines).items():
        if n > 1 and ln not in {x.strip() for x in in_paras}:
            finds.append({"kind": "repeated line", "tokens": estimate_tokens(ln) * (n - 1), "text": ln[:80],
                          "fix": f"appears {n} times; keep one"})
    for m in re.finditer(r"[A-Za-z0-9+/=]{200,}", prompt):
        finds.append({"kind": "encoded data", "tokens": estimate_tokens(m.group()), "text": m.group()[:40] + "…",
                      "fix": "send a file reference or a short summary, not the raw data"})
    for m in re.finditer(r"(\{[^{}]{600,}\}|\[[^\[\]]{600,}\])", prompt):
        finds.append({"kind": "long pasted JSON", "tokens": estimate_tokens(m.group()), "text": m.group()[:60] + "…",
                      "fix": "keep one short example; move the rest to retrieval"})
    for pat in BOILERPLATE:
        for m in re.finditer(pat, prompt, re.I):
            finds.append({"kind": "boilerplate", "tokens": estimate_tokens(m.group()), "text": m.group(),
                          "fix": "has little effect on modern models; cut it"})
    ws = sum(len(m.group()) - 1 for m in re.finditer(r"[ \t]{3,}|\n{3,}", prompt))
    if ws > 40:
        finds.append({"kind": "extra whitespace", "tokens": max(1, ws // 4), "text": f"{ws} characters",
                      "fix": "collapse runs of spaces and blank lines"})
    wasted = min(total, sum(f["tokens"] for f in finds))
    out = {"tokens": total, "wasted_tokens": wasted, "wasted_pct": round(100 * wasted / total, 1) if total else 0.0,
           "findings": sorted(finds, key=lambda f: -f["tokens"])}
    if calls_per_month and price:
        out["wasted_per_month_gbp"] = round(wasted * calls_per_month * price.input_per_m / 1e6, 2)
    return out


# --------------------------------------------------------------------------------- framework callbacks
def _num(d: dict, *keys) -> int | None:
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return int(d[k])
    return None


class LangChainCallback:
    """Pass as `callbacks=[LangChainCallback(ledger, "sales", "lead-agent", price)]` to a LangChain chat model or
    chain. Reads token usage from `llm_output["token_usage"]` or each message's `usage_metadata`."""

    raise_error = False
    run_inline = True
    ignore_llm = ignore_chain = ignore_agent = ignore_retriever = ignore_chat_model = False
    ignore_retry = ignore_custom_event = False

    def __init__(self, ledger: Ledger, team: str, agent: str, price: Price, model: str = ""):
        self.ledger, self.team, self.agent, self.price, self.model = ledger, team, agent, price, model

    def on_llm_end(self, response, **kw) -> None:
        out = getattr(response, "llm_output", None) or {}
        usage = out.get("token_usage") or out.get("usage") or {}
        t_in = _num(usage, "prompt_tokens", "input_tokens")
        t_out = _num(usage, "completion_tokens", "output_tokens")
        if t_in is None:
            t_in = t_out = 0
            for gens in getattr(response, "generations", []) or []:
                for g in gens:
                    um = getattr(getattr(g, "message", None), "usage_metadata", None) or {}
                    t_in += _num(um, "input_tokens") or estimate_tokens(getattr(g, "text", ""))
                    t_out += _num(um, "output_tokens") or estimate_tokens(getattr(g, "text", ""))
        model = self.model or out.get("model_name") or out.get("model") or "langchain"
        self.ledger.record(self.team, self.agent, model, t_in, t_out or 0, self.price.cost(t_in, t_out or 0))

    def __getattr__(self, name):                      # every other LangChain hook is a no-op
        if name.startswith("on_"):
            return lambda *a, **k: None
        raise AttributeError(name)


def record_llamaindex(ledger: Ledger, team: str, agent: str, price: Price, response, model: str = "") -> dict:
    """Record a LlamaIndex chat or completion response; usage comes from `response.raw` (OpenAI-style or Ollama)."""
    raw = getattr(response, "raw", None) or {}
    if not isinstance(raw, dict):
        raw = getattr(raw, "model_dump", lambda: {})()
    usage = raw.get("usage") or raw
    t_in = _num(usage, "prompt_tokens", "input_tokens", "prompt_eval_count")
    t_out = _num(usage, "completion_tokens", "output_tokens", "eval_count")
    text = str(getattr(response, "text", "") or getattr(getattr(response, "message", None), "content", ""))
    t_in = t_in if t_in is not None else 0
    t_out = t_out if t_out is not None else estimate_tokens(text)
    m = model or raw.get("model") or "llamaindex"
    ledger.record(team, agent, m, t_in, t_out, price.cost(t_in, t_out))
    return {"model": m, "tokens_in": t_in, "tokens_out": t_out}


# ------------------------------------------------------------------------------------------ settings page
def settings_page(ledger: Ledger, token: str, message: str = "") -> str:
    rows = ledger.db.execute("select team, monthly, alerts from budgets order by team").fetchall()
    trs = "".join(
        f"<tr><td>{html.escape(t)}</td><td>£{ledger.month_spend(t):,.2f}</td>"
        f"<td><form method=post><input type=hidden name=t value='{token}'><input type=hidden name=team "
        f"value='{html.escape(t, quote=True)}'><input name=monthly value='{m:g}' size=8> "
        f"<input name=alerts value='{html.escape(','.join(str(x) for x in json.loads(a)))}' size=10> "
        f"<button>Save</button></form></td></tr>" for t, m, a in rows)
    note = f"<p class=note>{html.escape(message)}</p>" if message else ""
    return ("<!doctype html><meta charset=utf-8><title>MİZAN budgets</title><style>body{font-family:Helvetica,Arial;"
            "max-width:760px;margin:30px auto}h1{color:#1F5AA6}td,th{padding:6px 10px;border-bottom:1px solid #ddd;"
            "text-align:left}button{background:#1F5AA6;color:#fff;border:0;padding:5px 12px;border-radius:4px}"
            ".note{background:#EAF4EA;border-left:4px solid #5BAE5B;padding:8px}</style>"
            f"<h1>Monthly budgets</h1>{note}<table><tr><th>Team</th><th>Spent this month</th>"
            f"<th>Budget (£) and alert levels (%)</th></tr>{trs}</table><h2>Add a team</h2><form method=post>"
            f"<input type=hidden name=t value='{token}'><input name=team placeholder=team> "
            "<input name=monthly placeholder='£ a month' size=8> <input name=alerts value='50,80,100' size=10> "
            "<button>Add</button></form>")


def apply_setting(ledger: Ledger, form: dict) -> str:
    team = (form.get("team") or "").strip()
    if not re.fullmatch(r"[\w .-]{1,40}", team):
        raise ValueError("team name: letters, numbers, spaces, dots and dashes, up to 40")
    monthly = float(form.get("monthly", ""))
    if not 0 <= monthly <= 1_000_000:
        raise ValueError("budget must be between £0 and £1,000,000")
    alerts = tuple(sorted({int(x) for x in str(form.get("alerts", "50,80,100")).split(",") if x.strip()}))
    if not alerts or any(not 1 <= x <= 200 for x in alerts):
        raise ValueError("alert levels are percentages between 1 and 200")
    ledger.set_budget(team, monthly, alerts)
    return f"{team}: £{monthly:,.2f} a month, alerts at {', '.join(map(str, alerts))}%"


def settings_handler(ledger: Ledger, token: str):
    from http.server import BaseHTTPRequestHandler
    from urllib.parse import parse_qs, urlparse

    class H(BaseHTTPRequestHandler):
        def _page(self, code: int, body: str) -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            q = parse_qs(urlparse(self.path).query)
            if q.get("t", [""])[0] != token:
                return self._page(403, "Open the link printed by mizan settings.")
            self._page(200, settings_page(ledger, token))

        def do_POST(self):
            n = min(int(self.headers.get("Content-Length", 0)), 10_000)
            form = {k: v[0] for k, v in parse_qs(self.rfile.read(n).decode()).items()}
            if form.get("t") != token:
                return self._page(403, "bad token")
            try:
                msg = apply_setting(ledger, form)
            except ValueError as e:
                msg = f"Not saved: {e}"
            self._page(200, settings_page(ledger, token, msg))

        def log_message(self, *a):
            pass

    return H


def new_token() -> str:
    return secrets.token_urlsafe(16)



def import_calls(ledger, path, price_in: float = 0.0, price_out: float = 0.0, prices: dict | None = None) -> dict:
    """Reads the call log that MUAVİN, ULAK and MİMAR write (MIZAN_CALLS=...jsonl) into the ledger.

    Each line: {"at", "team", "agent", "model", "t_in", "t_out", "seconds"}. Cost is tokens times the price per
    million (in pounds), from `prices` per model or the flat price_in/price_out; local models cost 0 unless given a
    price. Lines already imported are skipped: the number done is kept in <log>.mizan-offset."""
    import json as _json
    from pathlib import Path as _P

    log = _P(path).expanduser()
    mark = log.with_name(log.name + ".mizan-offset")
    done = int(mark.read_text()) if mark.exists() else 0
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    added, bad, cost_total = 0, 0, 0.0
    for raw in lines[done:]:
        try:
            r = _json.loads(raw)
            pin, pout = (prices or {}).get(r["model"], (price_in, price_out))
            cost = (int(r["t_in"]) * pin + int(r["t_out"]) * pout) / 1e6
            ledger.record(r.get("team", "default"), r["agent"], r["model"], int(r["t_in"]), int(r["t_out"]), cost,
                          at=r.get("at"))
            added += 1
            cost_total += cost
        except (ValueError, KeyError, TypeError):
            bad += 1
    mark.write_text(str(len(lines)))
    return {"imported": added, "skipped_bad": bad, "already_done": done, "cost_gbp": round(cost_total, 4)}
