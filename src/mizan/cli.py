"""mizan allocate REQUESTS.json --capacity 50000 [--rule maxmin]
mizan study [--rounds 2000] [--out results]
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
    args = p.parse_args(argv)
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


if __name__ == "__main__":
    raise SystemExit(main())
