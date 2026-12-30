"""mizan allocate REQUESTS.json --capacity 50000 [--rule maxmin]
mizan study [--rounds 2000] [--out results]
mizan proxy mizan.json [--port 8792]            OpenAI-compatible gateway with budgets, cache and routing
mizan budget TEAM POUNDS | spend [--by agent] | bill TEAM MONTH | dashboard | route "PROMPT" | compress CHAT.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import RULES, Request, allocate, auction_prices, jain


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="mizan", description="Token budgets and fair shares between agents")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("allocate", help="share a capacity between requests in a JSON file")
    a.add_argument("requests", type=Path, help='[{"agent": "planner", "need": 4000, "value": 3, "minimum": 500}, ...]')
    a.add_argument("--capacity", type=float, required=True)
    a.add_argument("--rule", choices=RULES, default="maxmin")
    s = sub.add_parser("study", help="the allocation-rule simulation study and its figure")
    s.add_argument("--rounds", type=int, default=2000)
    s.add_argument("--out", type=Path, default=Path("results"))
    _more_parsers(sub)
    args = p.parse_args(argv)
    if args.cmd in MORE:
        return _more(args)
    if args.cmd == "allocate":
        reqs = [Request(**r) for r in json.loads(args.requests.read_text())]
        got = allocate(args.capacity, reqs, args.rule)
        prices = auction_prices(args.capacity, reqs) if args.rule == "auction" else {}
        for r in reqs:
            extra = f"  price/unit {prices[r.agent]:.4f}" if prices else ""
            print(f"{r.agent:<14} asked {r.need:>10,.0f}  gets {got[r.agent]:>10,.0f}{extra}")
        print(f"total {sum(got.values()):,.0f} of {args.capacity:,.0f}; fairness "
              f"{jain([got[r.agent] / r.need for r in reqs if r.need]):.3f}")
        return 0
    from . import study
    rows = study.run(rounds=args.rounds)
    study.save(rows, args.out)
    study.figures(rows, args.out)
    print(f"wrote {args.out}/study.csv and allocation_rules.png")
    return 0



MORE = {"proxy", "budget", "spend", "bill", "dashboard", "route", "compress"}


def _more_parsers(sub) -> None:
    x = sub.add_parser("proxy", help="OpenAI-compatible gateway on this computer: team budgets, cache, routing")
    x.add_argument("config", type=Path, help="mizan.json with routes and team budgets")
    x.add_argument("--port", type=int, default=8792)
    x.add_argument("--db", type=Path, default=Path("mizan.db"))
    x = sub.add_parser("budget", help="set a team's monthly budget in pounds (alerts at 50, 80 and 100%%)")
    x.add_argument("team")
    x.add_argument("pounds", type=float)
    x.add_argument("--db", type=Path, default=Path("mizan.db"))
    x = sub.add_parser("spend", help="spend, success rate and cost per success")
    x.add_argument("--by", choices=("team", "agent", "model"), default="team")
    x.add_argument("--month", help="YYYY-MM (default: all)")
    x.add_argument("--db", type=Path, default=Path("mizan.db"))
    x = sub.add_parser("bill", help="a team's bill for a month")
    x.add_argument("team")
    x.add_argument("month", help="YYYY-MM")
    x.add_argument("--markup", type=float, default=0.0, help="e.g. 0.2 for a 20%% service charge")
    x.add_argument("--db", type=Path, default=Path("mizan.db"))
    x.add_argument("--out", type=Path, default=Path("out"))
    x = sub.add_parser("dashboard", help="an HTML page of spend against budgets")
    x.add_argument("--month")
    x.add_argument("--db", type=Path, default=Path("mizan.db"))
    x.add_argument("--out", type=Path, default=Path("out"))
    x = sub.add_parser("route", help="how hard a prompt looks, and which models in the config would be tried")
    x.add_argument("prompt")
    x.add_argument("--config", type=Path)
    x = sub.add_parser("compress", help="shorten a chat history (JSON list of messages) to a token target")
    x.add_argument("chat", type=Path)
    x.add_argument("--tokens", type=int, default=2000)


def _more(a) -> int:
    from . import more
    if a.cmd == "route":
        print("difficulty:", ["easy", "medium", "hard"][more.difficulty(a.prompt)])
        if a.config:
            cfg = json.loads(a.config.read_text())
            rs = [more.Route(r["model"], int(r.get("tier", 1)), more.Price(r.get("in", 0), r.get("out", 0)))
                  for r in cfg["routes"]]
            print("try in order:", ", ".join(r.model for r in more.route(a.prompt, rs)))
        return 0
    if a.cmd == "compress":
        msgs = json.loads(a.chat.read_text())
        out = more.compress(msgs, a.tokens)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    led = more.Ledger(a.db, alert=lambda team, level, text: print("ALERT:", text))
    if a.cmd == "budget":
        led.set_budget(a.team, a.pounds)
        print(f"{a.team}: £{a.pounds:,.2f} a month; spent this month £{led.month_spend(a.team):,.2f}")
    elif a.cmd == "spend":
        for r in led.summary(a.month, a.by):
            print(f"{str(r[a.by]):20} {r['calls']:>6} calls  £{r['cost_gbp']:>10,.4f}  success "
                  f"{r['success_rate'] if r['success_rate'] is not None else '—'}  per success "
                  f"{r['cost_per_success'] if r['cost_per_success'] else '—'}  cache hits {r['cache_hits']}")
    elif a.cmd == "bill":
        a.out.mkdir(parents=True, exist_ok=True)
        f = a.out / f"bill_{a.team}_{a.month}.md"
        f.write_text(led.bill(a.team, a.month, a.markup), encoding="utf-8")
        print(f"written to {f}")
    elif a.cmd == "dashboard":
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "dashboard.html").write_text(more.dashboard(led, a.month), encoding="utf-8")
        print(f"written to {a.out}/dashboard.html")
    elif a.cmd == "proxy":  # pragma: no cover - a blocking server
        import os
        import secrets
        from http.server import ThreadingHTTPServer
        token = os.environ.get("MIZAN_TOKEN") or secrets.token_urlsafe(24)
        gw = more.from_config(json.loads(a.config.read_text()), led, more.Cache(a.db.with_suffix(".cache.db")))
        print(f"OpenAI-compatible endpoint: http://127.0.0.1:{a.port}/v1  (API key: {token}; send X-Team)")
        ThreadingHTTPServer(("127.0.0.1", a.port), more.proxy_handler(gw, token)).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
