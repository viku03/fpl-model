"""Mini-league rivals: ownership, captaincy, gap to first, and the automatic risk setting."""
import json
import urllib.request

from fpl.sources import sources
from fpl.settings import load_config



def get(path):
    req = urllib.request.Request(f"{sources()['game_api']}/{path}", headers={"User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(req, timeout=20))


def risk_settings(gap, weeks_left):
    # points a week to make up -> how many differentials and how much risk
    weeks_left = max(weeks_left, 1)
    per_week = gap / weeks_left  # points a week you need to make up
    if gap <= 0:
        return {"max_differentials": 1, "risk": -0.3}
    return {"max_differentials": int(min(6, max(1, round(per_week + 0.5)))),
            "risk": round(min(1.0, per_week / 6), 2)}


def ownership_from_picks(all_picks):
    # only fielded players count (bench boost benches have multiplier 1)
    own, cap = {}, {}
    for picks in all_picks:
        for p in picks:
            if p["multiplier"] > 0:
                own[p["element"]] = own.get(p["element"], 0) + 1
            if p["is_captain"]:
                cap[p["element"]] = cap.get(p["element"], 0) + 1
    return own, cap


def main():
    cfg = load_config()
    if not cfg.get("league_id") or not cfg.get("entry_id"):
        print("No league_id / entry_id set (config.json or FPL_LEAGUE_ID / FPL_ENTRY_ID): skipping rivals")
        return
    boot = get("bootstrap-static/")
    last_gw = max(e["id"] for e in boot["events"] if e["finished"] or e["is_current"])
    standings = get(f"leagues-classic/{cfg['league_id']}/standings/")["standings"]["results"]
    me = next(r for r in standings if r["entry"] == cfg["entry_id"])
    rivals = [r for r in standings if r["entry"] != cfg["entry_id"]]
    own, cap = ownership_from_picks([get(f"entry/{r['entry']}/event/{last_gw}/picks/")["picks"] for r in rivals])
    n = len(rivals)
    leader = max(r["total"] for r in rivals) if rivals else me["total"]
    weeks_left = 38 - last_gw
    out = dict(league=cfg["league_id"], gameweek=last_gw, rivals=n, my_total=me["total"], leader_total=leader,
               gap=leader - me["total"], weeks_left=weeks_left,
               ownership={str(k): v / n for k, v in own.items()},
               captaincy={str(k): v / n for k, v in cap.items()},
               **risk_settings(leader - me["total"], weeks_left))
    json.dump(out, open("data/rivals.json", "w"), indent=1)
    print(f"Saved data/rivals.json: {n} rivals, {out['gap']} pts behind first with {weeks_left} weeks left "
          f"-> up to {out['max_differentials']} differentials, risk {out['risk']}")


if __name__ == "__main__":
    main()
