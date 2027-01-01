"""The call log written by MUAVİN, ULAK and MİMAR is read into the ledger once, with costs when priced."""
import json

from mizan import plan
from mizan.cli import main
from mizan.more import Ledger


def _log(path, rows):
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


ROW = {"at": "2027-01-02T10:00:00", "team": "whatsapp", "agent": "ulak", "model": "qwen2.5:7b", "t_in": 800,
       "t_out": 200, "seconds": 1.2}


def test_import_once_and_price(tmp_path):
    log = tmp_path / "calls.jsonl"
    _log(log, [ROW, {**ROW, "agent": "mimar", "team": "content"}, {"broken": 1}])
    led = Ledger(tmp_path / "m.db")
    r = plan.import_calls(led, log, price_in=1.0, price_out=4.0)
    assert r["imported"] == 2 and r["skipped_bad"] == 1 and r["cost_gbp"] == round(2 * (800 + 800) / 1e6, 4)
    assert plan.import_calls(led, log)["imported"] == 0            # nothing twice
    _log(log, [ROW])
    assert plan.import_calls(led, log)["imported"] == 1
    teams = {row["team"] for row in led.summary()}
    assert teams == {"whatsapp", "content"}


def test_command(tmp_path, capsys):
    log = tmp_path / "calls.jsonl"
    _log(log, [ROW])
    main(["import-calls", str(log), "--db", str(tmp_path / "m.db")])
    assert "1 new calls imported" in capsys.readouterr().out

