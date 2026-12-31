"""European and domestic cup fixtures for English clubs (cached by day)."""
import datetime as dt
import json
import time
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from fpl.sources import sources

SRC = sources()
LEAGUES = list(SRC["cup_competitions"])

START = dt.date(2022, 7, 1)
CACHE = "data/cups"
os.makedirs(CACHE, exist_ok=True)
today = dt.date.today()
STARTED = time.time()
BUDGET = 150  # seconds: a throttled feed made whole runs hang; past that, cached days are used


def fetch(league, day):
    path = f"{CACHE}/{league}_{day:%Y%m%d}.json"
    settled = day < today - dt.timedelta(days=7)  # old enough that the cached copy won't change
    if os.path.exists(path) and (settled or time.time() - STARTED > BUDGET):
        return path
    url = SRC["cups_url"].format(competition=league, day=f"{day:%Y%m%d}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(5):
        if time.time() - STARTED > BUDGET:
            break
        try:
            data = json.load(urllib.request.urlopen(req, timeout=20))
            with open(path + ".part", "w") as f:
                json.dump(data["events"], f)  # no "events" at all is an error reply, not a day without matches
            os.replace(path + ".part", path)  # a crash never leaves a half-written cache file
            return path
        except Exception:
            time.sleep(2 ** attempt)  # the feed throttles bursts; back off and retry
    return path if os.path.exists(path) else None  # keep the last good copy rather than losing the day


def main():
    days = [START + dt.timedelta(days=i) for i in range((today + dt.timedelta(days=42) - START).days)]
    days = [d for d in days if d.month not in (6,)]  # no club football in June
    jobs = [(lg, d) for lg in LEAGUES for d in days]
    with ThreadPoolExecutor(6) as ex:
        paths = list(ex.map(lambda j: fetch(*j), jobs))

    rows = []
    for (league, _), path in zip(jobs, paths, strict=False):
        if not path:
            continue
        for ev in json.load(open(path)):
            comp = ev["competitions"][0]
            if any(w in ev["status"]["type"]["name"] for w in ("POSTPONED", "CANCELED")):
                continue  # a called-off match doesn't tire anyone
            for c in comp["competitors"]:
                rows.append(dict(date=ev["date"], comp=SRC["cup_competitions"][league], team=c["team"]["displayName"],
                                 status=ev["status"]["type"]["name"]))
    if not rows:
        raise SystemExit("No cup fixtures could be read, keeping the last saved ones")
    df = pd.DataFrame(rows).drop_duplicates()
    df.to_csv("data/cups.csv", index=False)
    failed = paths.count(None)
    print(f"Saved data/cups.csv: {len(df)} team-matches, {df.team.nunique()} teams, failed days {failed}")
    if failed:
        print("  Some days could not be downloaded; run again later to fill them in (finished ones are cached)")


if __name__ == "__main__":
    main()
