"""Seconds until <minutes> before the next FPL deadline (for scripts/run_before_deadline.sh).

    python -m fpl.deadline 90     # prints seconds to wait (0 if already inside the window)
    python -m fpl.deadline show   # prints the deadline in Dublin time"""
import datetime as dt
import json
import sys
import urllib.request
from zoneinfo import ZoneInfo


def next_deadline(boot, now):
    times = [dt.datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) for e in boot["events"]]
    future = [t for t in times if t > now]
    return min(future) if future else None


def wait_seconds(deadline, now, minutes):
    return max(0, int((deadline - dt.timedelta(minutes=minutes) - now).total_seconds()))


def load_boot():
    try:
        from fpl.sources import sources
        req = urllib.request.Request(sources()["game_api"] + "/bootstrap-static/", headers={"User-Agent": "Mozilla/5.0"})
        return json.loads(urllib.request.urlopen(req, timeout=30).read())
    except Exception:  # noqa: BLE001  (offline: the last download still has the deadlines)
        return json.load(open("data/boot.json"))


if __name__ == "__main__":
    now = dt.datetime.now(dt.timezone.utc)
    d = next_deadline(load_boot(), now)
    if d is None:
        sys.exit("No deadline left this season")
    if sys.argv[1:] == ["show"]:
        print(d.astimezone(ZoneInfo("Europe/Dublin")).strftime("%a %d %b %H:%M"))
    else:
        print(wait_seconds(d, now, int(sys.argv[1]) if len(sys.argv) > 1 else 90))
