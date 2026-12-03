"""Keep a history of what FPL shows before each deadline, which FPL itself doesn't keep.

    .venv/bin/python -m fpl.snapshot            # fetch live data and save what changed
    .venv/bin/python -m fpl.snapshot --local    # use data/boot.json from the last refresh (run.sh does this)

Appends to data/snapshots/players.csv one row per player whose news, availability, price, set-piece order or
transfer counts changed since his last saved row, stamped with the time it was seen. Set-piece notes go to
data/snapshots/setpieces/<time>.json when they change. After a season this gives penalty takers, flag timing and
pre-deadline transfer momentum at each deadline, so they can be tested as model features."""
import csv
import datetime as dt
import json
import os
import sys
import urllib.request

DIR = "data/snapshots"
FIELDS = ["status", "chance_of_playing_next_round", "chance_of_playing_this_round", "news", "news_added", "now_cost",
          "selected_by_percent", "transfers_in_event", "transfers_out_event", "ep_next", "ep_this", "form",
          "penalties_order", "corners_and_indirect_freekicks_order", "direct_freekicks_order", "team"]
COLS = ["seen", "event", "id", "web_name"] + FIELDS


def fetch(path):
    from fpl.sources import sources
    req = urllib.request.Request(sources()["game_api"] + path, headers={"User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


def next_event(boot):
    up = [e["id"] for e in boot["events"] if not e.get("finished") and not e.get("is_current")]
    nxt = [e["id"] for e in boot["events"] if e.get("is_next")]
    return (nxt or up or [None])[0]


def last_rows(path):
    last = {}
    if os.path.exists(path):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                last[r["id"]] = r
    return last


def changed_rows(boot, last, seen):
    ev = next_event(boot)
    out = []
    for e in boot["elements"]:
        row = {"seen": seen, "event": ev, "id": str(e["id"]), "web_name": e.get("web_name", "")}
        row.update({k: "" if e.get(k) is None else str(e.get(k)) for k in FIELDS})
        prev = last.get(row["id"])
        if prev is None or any(prev.get(k, "") != row[k] for k in FIELDS):
            out.append(row)
    return out


def save_players(boot, seen, folder=DIR):
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/players.csv"
    rows = changed_rows(boot, last_rows(path), seen)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerows(rows)
    return len(rows)


def save_setpieces(notes, seen, folder=DIR):
    d = f"{folder}/setpieces"
    os.makedirs(d, exist_ok=True)
    files = sorted(os.listdir(d))
    if files and json.load(open(f"{d}/{files[-1]}")) == notes:
        return False
    json.dump(notes, open(f"{d}/{seen.replace(':', '')}.json", "w"))
    return True


def main(local=False):
    seen = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    boot = json.load(open("data/boot.json")) if local else fetch("/bootstrap-static/")
    n = save_players(boot, seen)
    try:
        sp = save_setpieces(fetch("/team/set-piece-notes/"), seen)
    except Exception as e:  # noqa: BLE001  (optional extra; never block the run)
        print(f"  set-piece notes not saved: {e}")
        sp = False
    print(f"Snapshot {seen}: {n} player rows changed{', set-piece notes changed' if sp else ''}")


if __name__ == "__main__":
    main(local="--local" in sys.argv)
