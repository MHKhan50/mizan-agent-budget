"""Running MİZAN in front of real agents: money, time and call limits as well as tokens; a shared pool with
priorities that takes back what an agent did not use; a response cache; routing each request to the cheapest model
that can do it; history compression; a ledger by team, agent and model with monthly team budgets, alerts, bills and
cost per success; provider adapters; an OpenAI-compatible budget proxy; and a dashboard page.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .allocate import Request, allocate
from .budget import Budget, BudgetExceeded, Price, estimate_tokens

BLUE, YELLOW, GREEN, RED = "#1F5AA6", "#F2B705", "#5BAE5B", "#D62828"


# --------------------------------------------------------------------------- limits beyond tokens

@dataclass
class Limits:
    """Tokens, money (£), wall-clock seconds and number of calls for one run; any of them may be None."""
    tokens: int | None = None
    money: float | None = None
    seconds: float | None = None
    calls: int | None = None
    price: Price = field(default_factory=Price)
    started: float = field(default_factory=time.monotonic)
    used_tokens: int = 0
    spent: float = 0.0
    n: int = 0

    def check(self, prompt: str, max_out: int) -> None:
        need = estimate_tokens(prompt)
        if self.calls is not None and self.n >= self.calls:
            raise BudgetExceeded(f"call limit of {self.calls} reached")
        if self.seconds is not None and time.monotonic() - self.started > self.seconds:
            raise BudgetExceeded(f"time limit of {self.seconds:.0f} s reached")
        if self.tokens is not None and self.used_tokens + need + max_out > self.tokens:
            raise BudgetExceeded("token limit would be passed by this call")
        if self.money is not None and self.spent + self.price.cost(need, max_out) > self.money:
            raise BudgetExceeded(f"money limit of £{self.money:.2f} would be passed by this call")

    def record(self, t_in: int, t_out: int) -> float:
        c = self.price.cost(t_in, t_out)
        self.used_tokens += t_in + t_out
        self.spent += c
        self.n += 1
        return c


# --------------------------------------------------------------------------- shared pool with priorities

class Pool:
    """One budget shared by many agents. Each asks for a lease; leases are cut by priority when the pool is short
    (value-weighted shares with guaranteed minimums); what an agent does not use goes back to the pool."""

    def __init__(self, capacity: float):
        self.capacity, self.free = float(capacity), float(capacity)
        self.leases: dict[str, float] = {}
        self.lock = threading.Lock()

    def lease(self, requests: list[Request], rule: str = "value") -> dict[str, float]:
        with self.lock:
            got = allocate(self.free, requests, rule)
            for a, v in got.items():
                self.leases[a] = self.leases.get(a, 0.0) + v
                self.free -= v
            return got

    def give_back(self, agent: str, used: float) -> float:
        """Close an agent's lease; returns how much went back to the pool."""
        with self.lock:
            held = self.leases.pop(agent, 0.0)
            back = max(0.0, held - used)
            self.free += back
            return back


# --------------------------------------------------------------------------- cache

class Cache:
    """Exact-match cache of model answers (same model, system, prompt and output cap), with an expiry.
    Only use it where the same question should get the same answer."""

    def __init__(self, path: Path | str = ":memory:", ttl: float = 7 * 86400):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute("create table if not exists cache (k text primary key, reply text, t_in int, t_out int, "
                        "at real)")
        self.ttl, self.hits, self.misses, self.saved_tokens = ttl, 0, 0, 0

    @staticmethod
    def key(model: str, system: str, user: str, max_tokens: int) -> str:
        return hashlib.sha256(json.dumps([model, system, user, max_tokens]).encode()).hexdigest()

    def get(self, k: str) -> str | None:
        row = self.db.execute("select reply, t_in, t_out, at from cache where k=?", (k,)).fetchone()
        if row and time.time() - row[3] <= self.ttl:
            self.hits += 1
            self.saved_tokens += row[1] + row[2]
            return row[0]
        self.misses += 1
        return None

    def put(self, k: str, reply: str, t_in: int, t_out: int) -> None:
        self.db.execute("insert or replace into cache values (?,?,?,?,?)", (k, reply, t_in, t_out, time.time()))
        self.db.commit()


# --------------------------------------------------------------------------- routing and compression

HARD = re.compile(r"(?i)\b(prove|derive|refactor|architecture|legal|contract|diagnos|step[- ]by[- ]step|analy[sz]e|"
                  r"compare|plan|strategy|why)\b")
CODE = re.compile(r"```|\bdef |\bclass |\bfunction\b|\{\s*\n|\bSELECT\b", re.I)


def difficulty(prompt: str) -> int:
    """0 easy, 1 medium, 2 hard: from length, code, maths and words that ask for reasoning."""
    score = 0
    toks = estimate_tokens(prompt)
    score += 1 if toks > 800 else 0
    score += 1 if CODE.search(prompt) else 0
    score += 1 if HARD.search(prompt) else 0
    score += 1 if len(re.findall(r"[=+\-*/^]\s*\d", prompt)) > 3 else 0
    return min(2, score)


@dataclass
class Route:
    model: str
    tier: int  # the hardest difficulty this model is trusted with
    price: Price = field(default_factory=Price)


def route(prompt: str, routes: list[Route]) -> list[Route]:
    """Models to try, cheapest first, among those trusted with this difficulty (a weaker model is never a fallback
    for a hard request). If none is trusted with it, the strongest models are tried."""
    d = difficulty(prompt)

    def cost(r):
        return r.price.input_per_m + r.price.output_per_m
    ok = sorted([r for r in routes if r.tier >= d], key=cost)
    if ok:
        return ok
    top = max((r.tier for r in routes), default=0)
    return sorted([r for r in routes if r.tier == top], key=cost)


def compress(messages: list[dict], target_tokens: int, keep_last: int = 4) -> list[dict]:
    """Shorten a chat history to fit: keep system messages and the last turns, squeeze repeated lines and spaces,
    and replace the oldest turns with a short note of what was dropped."""
    def toks(ms):
        return sum(estimate_tokens(m.get("content", "")) for m in ms)
    sys_msgs = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    squeezed = []
    for m in rest:
        seen, lines = set(), []
        for ln in str(m.get("content", "")).splitlines():
            s = re.sub(r"[ \t]+", " ", ln).strip()
            if s and s not in seen:
                seen.add(s)
                lines.append(s)
        squeezed.append({**m, "content": "\n".join(lines)})
    head, tail = squeezed[:-keep_last] if len(squeezed) > keep_last else [], squeezed[-keep_last:]
    dropped = 0
    while head and toks(sys_msgs + head + tail) > target_tokens:
        head.pop(0)
        dropped += 1
    note = ([{"role": "system", "content": f"({dropped} earlier messages left out to save space)"}] if dropped
            else [])
    out = sys_msgs + note + head + tail
    while toks(out) > target_tokens and len(tail) > 1:
        tail.pop(0)
        out = sys_msgs + note + head + tail
    return out


# --------------------------------------------------------------------------- ledger, teams, alerts, bills

class Ledger:
    """Every call by team, agent and model, with cost and whether the task succeeded; monthly budgets per team."""

    def __init__(self, path: Path | str = "mizan.db", alert=None):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(
            "create table if not exists calls (at text, team text, agent text, model text, t_in int, t_out int, "
            "cost real, ok int, cached int default 0);"
            "create table if not exists budgets (team text primary key, monthly real, alerts text);"
            "create table if not exists alerts_sent (team text, month text, level int, "
            "primary key(team, month, level));")
        self.alert = alert or (lambda team, level, text: None)
        self.lock = threading.Lock()

    def set_budget(self, team: str, monthly: float, alerts: tuple = (50, 80, 100)) -> None:
        self.db.execute("insert or replace into budgets values (?,?,?)", (team, monthly, json.dumps(list(alerts))))
        self.db.commit()

    def month_spend(self, team: str, month: str | None = None) -> float:
        month = month or datetime.now(timezone.utc).strftime("%Y-%m")
        r = self.db.execute("select coalesce(sum(cost),0) from calls where team=? and substr(at,1,7)=?",
                            (team, month)).fetchone()
        return float(r[0])

    def left(self, team: str) -> float | None:
        b = self.db.execute("select monthly from budgets where team=?", (team,)).fetchone()
        return None if not b else b[0] - self.month_spend(team)

    def record(self, team: str, agent: str, model: str, t_in: int, t_out: int, cost: float, ok: bool | None = None,
               cached: bool = False, at: str | None = None) -> None:
        at = at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.lock:
            self.db.execute("insert into calls values (?,?,?,?,?,?,?,?,?)",
                            (at, team, agent, model, t_in, t_out, cost, None if ok is None else int(ok), int(cached)))
            self.db.commit()
            self._alerts(team, at[:7])

    def _alerts(self, team: str, month: str) -> None:
        b = self.db.execute("select monthly, alerts from budgets where team=?", (team,)).fetchone()
        if not b or b[0] <= 0:
            return
        pct = 100 * self.month_spend(team, month) / b[0]
        for level in json.loads(b[1]):
            if pct >= level:
                try:
                    self.db.execute("insert into alerts_sent values (?,?,?)", (team, month, level))
                except sqlite3.IntegrityError:
                    continue
                self.db.commit()
                self.alert(team, level, f"{team} has used {pct:.0f}% of its £{b[0]:,.2f} budget for {month}")

    def summary(self, month: str | None = None, by: str = "team") -> list[dict]:
        if by not in ("team", "agent", "model"):
            raise ValueError("by is team, agent or model")
        q = (f"select {by}, count(*), sum(t_in), sum(t_out), sum(cost), sum(ok), count(ok), sum(cached) from calls "
             + ("where substr(at,1,7)=? " if month else "") + f"group by {by} order by sum(cost) desc")
        rows = self.db.execute(q, (month,) if month else ()).fetchall()
        out = []
        for name, n, ti, to, cost, oks, judged, cached in rows:
            out.append({by: name, "calls": n, "tokens_in": ti or 0, "tokens_out": to or 0,
                        "cost_gbp": round(cost or 0, 4), "success_rate": round(oks / judged, 3) if judged else None,
                        "cost_per_success": round(cost / oks, 4) if oks else None, "cache_hits": cached or 0})
        return out

    def daily(self, days: int = 30) -> list[tuple[str, float]]:
        rows = self.db.execute("select substr(at,1,10) d, sum(cost) from calls group by d order by d desc limit ?",
                               (days,)).fetchall()
        return [(d, round(c, 4)) for d, c in rows][::-1]

    def bill(self, team: str, month: str, rate_markup: float = 0.0) -> str:
        """A month's bill for one team, by agent and model; an optional markup for reselling."""
        rows = self.db.execute("select agent, model, count(*), sum(t_in), sum(t_out), sum(cost) from calls "
                               "where team=? and substr(at,1,7)=? group by agent, model order by sum(cost) desc",
                               (team, month)).fetchall()
        total = sum(r[5] for r in rows)
        lines = [f"# Usage bill: {team}, {month}", "", "| Agent | Model | Calls | Tokens in | Tokens out | Cost |",
                 "|---|---|---|---|---|---|"]
        lines += [f"| {a} | {m} | {n} | {ti:,} | {to:,} | £{c:,.4f} |" for a, m, n, ti, to, c in rows]
        lines += ["", f"Model cost: **£{total:,.2f}**"]
        if rate_markup:
            lines.append(f"With {rate_markup:.0%} service charge: **£{total * (1 + rate_markup):,.2f}**")
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- provider adapters

def _post(url: str, body: dict, headers: dict, opener=None, timeout: int = 300) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with (opener or urllib.request.urlopen)(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


class OpenAICompatible:
    """OpenAI's API and every server that copies it (Groq, Together, Mistral, vLLM, llama.cpp, LM Studio)."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", key_env: str = "OPENAI_API_KEY",
                 opener=None):
        self.model, self.base, self.key_env, self.opener = model, base_url.rstrip("/"), key_env, opener
        self.last_usage: dict = {}

    def chat(self, system: str, user: str, max_tokens: int = 512) -> str:
        key = os.environ.get(self.key_env, "")
        d = _post(f"{self.base}/chat/completions", {"model": self.model, "max_tokens": max_tokens, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user}]},
            {"Authorization": f"Bearer {key}"} if key else {}, self.opener)
        u = d.get("usage") or {}
        self.last_usage = {"prompt_eval_count": u.get("prompt_tokens", 0), "eval_count": u.get("completion_tokens", 0)}
        return d["choices"][0]["message"]["content"]


class MessagesAPI:
    """Providers with a /v1/messages endpoint (system prompt separate, usage as input/output tokens)."""

    def __init__(self, model: str, base_url: str = "https://api.anthropic.com/v1", key_env: str = "ANTHROPIC_API_KEY",
                 opener=None):
        self.model, self.base, self.key_env, self.opener = model, base_url.rstrip("/"), key_env, opener
        self.last_usage: dict = {}

    def chat(self, system: str, user: str, max_tokens: int = 512) -> str:
        d = _post(f"{self.base}/messages", {"model": self.model, "max_tokens": max_tokens, "system": system,
                                            "messages": [{"role": "user", "content": user}]},
                  {"x-api-key": os.environ.get(self.key_env, ""), "anthropic-version": "2023-06-01"}, self.opener)
        u = d.get("usage") or {}
        self.last_usage = {"prompt_eval_count": u.get("input_tokens", 0), "eval_count": u.get("output_tokens", 0)}
        return "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")


class OllamaChat:
    def __init__(self, model: str, host: str | None = None, opener=None):
        self.model, self.opener = model, opener
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.last_usage: dict = {}

    def chat(self, system: str, user: str, max_tokens: int = 512) -> str:
        d = _post(f"{self.host}/api/chat", {"model": self.model, "stream": False,
                                            "options": {"num_predict": max_tokens},
                                            "messages": [{"role": "system", "content": system},
                                                         {"role": "user", "content": user}]}, {}, self.opener)
        self.last_usage = {"prompt_eval_count": d.get("prompt_eval_count", 0), "eval_count": d.get("eval_count", 0)}
        return d["message"]["content"]


# --------------------------------------------------------------------------- everything around one call

class Gateway:
    """The full path of one request: team budget, cache, routing with fallback, limits, ledger."""

    def __init__(self, clients: dict[str, object], routes: list[Route], ledger: Ledger, cache: Cache | None = None):
        self.clients, self.routes, self.ledger, self.cache = clients, routes, ledger, cache

    def chat(self, team: str, agent: str, system: str, user: str, max_tokens: int = 512,
             check=None, limits: Limits | None = None) -> dict:
        left = self.ledger.left(team)
        if left is not None and left <= 0:
            raise BudgetExceeded(f"{team} has no budget left this month")
        tried = []
        for r in route(system + "\n" + user, self.routes):
            k = Cache.key(r.model, system, user, max_tokens)
            if self.cache and (hit := self.cache.get(k)) is not None:
                self.ledger.record(team, agent, r.model, 0, 0, 0.0, cached=True)
                return {"reply": hit, "model": r.model, "cached": True, "cost": 0.0, "tried": tried}
            if limits:
                limits.price = r.price
                limits.check(system + "\n" + user, max_tokens)
            est = r.price.cost(estimate_tokens(system + user), max_tokens)
            if left is not None and est > left:
                tried.append((r.model, "too expensive for what is left"))
                continue
            c = self.clients[r.model]
            reply = c.chat(system, user, max_tokens=max_tokens)
            u = getattr(c, "last_usage", None) or {}
            t_in = u.get("prompt_eval_count") or estimate_tokens(system + "\n" + user)
            t_out = u.get("eval_count") or estimate_tokens(reply)
            cost = r.price.cost(t_in, t_out)
            if limits:
                limits.record(t_in, t_out)
            ok = None if check is None else bool(check(reply))
            self.ledger.record(team, agent, r.model, t_in, t_out, cost, ok)
            if ok is False:
                tried.append((r.model, "answer failed the check"))
                continue
            if self.cache:
                self.cache.put(k, reply, t_in, t_out)
            return {"reply": reply, "model": r.model, "cached": False, "cost": cost, "tried": tried}
        raise BudgetExceeded("no model could answer within the budget: " + "; ".join(f"{m}: {w}" for m, w in tried))


def proxy_handler(gateway: Gateway, token: str):
    """An OpenAI-compatible /v1/chat/completions endpoint in front of the gateway. Callers send their team in
    X-Team and the shared token as a bearer token; the model they name is ignored in favour of routing."""
    from http.server import BaseHTTPRequestHandler

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                return self._send(404, {"error": "not found"})
            if self.headers.get("Authorization", "") != f"Bearer {token}":
                return self._send(401, {"error": "bad token"})
            n = int(self.headers.get("Content-Length", 0))
            if n > 5_000_000:
                return self._send(413, {"error": "too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                msgs = body.get("messages", [])
                system = "\n".join(m["content"] for m in msgs if m.get("role") == "system")
                user = "\n".join(f"{m['role']}: {m['content']}" for m in msgs if m.get("role") != "system")
                res = gateway.chat(self.headers.get("X-Team", "default"), self.headers.get("X-Agent", "proxy"),
                                   system, user, int(body.get("max_tokens", 512)))
            except BudgetExceeded as e:
                return self._send(429, {"error": {"message": str(e), "type": "budget_exceeded"}})
            except (ValueError, KeyError) as e:
                return self._send(400, {"error": str(e)})
            self._send(200, {"id": "mizan-" + hashlib.sha1(user.encode()).hexdigest()[:12], "object": "chat.completion",
                             "model": res["model"], "choices": [{"index": 0, "finish_reason": "stop",
                                                                 "message": {"role": "assistant",
                                                                             "content": res["reply"]}}],
                             "mizan": {"cached": res["cached"], "cost_gbp": round(res["cost"], 6)}})

        def log_message(self, *a):
            pass
    return H


# --------------------------------------------------------------------------- dashboard

def dashboard(ledger: Ledger, month: str | None = None) -> str:
    month = month or datetime.now(timezone.utc).strftime("%Y-%m")
    teams = ledger.summary(month, "team")
    bars, y = [], 40
    for t in teams:
        b = ledger.db.execute("select monthly from budgets where team=?", (t["team"],)).fetchone()
        limit = b[0] if b else max(t["cost_gbp"], 1e-9)
        share = min(1.0, t["cost_gbp"] / limit) if limit else 0
        col = RED if share >= 1 else YELLOW if share >= 0.8 else GREEN
        bars.append(f'<text x="10" y="{y + 14}" font-size="12">{_esc(t["team"])}</text>'
                    f'<rect x="140" y="{y}" width="360" height="18" fill="#eee"/>'
                    f'<rect x="140" y="{y}" width="{360 * share:.0f}" height="18" fill="{col}"/>'
                    f'<text x="510" y="{y + 14}" font-size="12">£{t["cost_gbp"]:,.2f}'
                    + (f' of £{b[0]:,.2f}' if b else "") + "</text>")
        y += 28
    days = ledger.daily()
    top = max([c for _, c in days] or [1]) or 1
    pts = " ".join(f"{140 + i * 360 / max(len(days) - 1, 1):.0f},{y + 120 - c / top * 100:.0f}"
                   for i, (_, c) in enumerate(days))
    rows = "".join(f"<tr><td>{_esc(str(a['agent']))}</td><td>{a['calls']}</td><td>£{a['cost_gbp']:,.4f}</td>"
                   f"<td>{a['success_rate'] if a['success_rate'] is not None else '—'}</td>"
                   f"<td>{_money(a['cost_per_success'])}</td></tr>"
                   for a in ledger.summary(month, "agent"))
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>MİZAN {month}</title><style>body{{font-family:"
            "system-ui,sans-serif;max-width:760px;margin:2rem auto}}table{{border-collapse:collapse;width:100%}}"
            "td,th{{border-bottom:1px solid #ddd;padding:4px 8px;text-align:left}}</style></head><body>"
            f"<h1>Agent spend, {month}</h1><svg width='720' height='{y + 140}' font-family='sans-serif'>"
            f"<text x='10' y='24' font-size='14'>Teams against their monthly budget</text>{''.join(bars)}"
            f"<text x='10' y='{y + 30}' font-size='12'>Daily spend</text>"
            f"<polyline points='{pts}' fill='none' stroke='{BLUE}' stroke-width='2'/></svg>"
            "<h2>Agents</h2><table><tr><th>Agent</th><th>Calls</th><th>Cost</th><th>Success rate</th>"
            f"<th>Cost per success</th></tr>{rows}</table></body></html>")


def _money(v) -> str:
    return f"£{v:.4f}" if v else "—"


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def from_config(cfg: dict, ledger: Ledger, cache: Cache | None = None) -> Gateway:
    """routes: [{"model", "provider": ollama|openai|messages, "tier", "in", "out", "base_url"?, "key_env"?}]"""
    clients, routes = {}, []
    for r in cfg["routes"]:
        prov = r.get("provider", "ollama")
        kw = {k: r[k] for k in ("base_url", "key_env") if k in r}
        clients[r["model"]] = (OllamaChat(r["model"], r.get("base_url")) if prov == "ollama"
                               else OpenAICompatible(r["model"], **kw) if prov == "openai"
                               else MessagesAPI(r["model"], **kw))
        routes.append(Route(r["model"], int(r.get("tier", 1)), Price(r.get("in", 0.0), r.get("out", 0.0))))
    for team, monthly in (cfg.get("teams") or {}).items():
        ledger.set_budget(team, float(monthly))
    return Gateway(clients, routes, ledger, cache)


__all__ = ["Budget"]
