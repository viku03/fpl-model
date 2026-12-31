"""Mini-league rivals: ownership, captaincy, gap to first, and the automatic risk setting."""
import json
import urllib.request

from fpl.sources import sources
from fpl.settings import load_config

MAX_DIFFERENTIALS = 6
MAX_RISK = 0.25


def get(path):
    req = urllib.request.Request(f"{sources()['game_api']}/{path}", headers={"User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(req, timeout=20))


def risk_settings(gap, weeks_left):
    """How much to chase. experiments/exp_risk.py replayed 74 past weeks: chasing hard (risk 1) gave up about 1
    predicted point a week for a slightly bigger swing, and lowered the chance of catching up with 22, 8 or 4 weeks
    left. A cap of 3 differentials cost about 2 a week and a cap of 1 about 4.7. So the cap stays loose and risk is
    only a tie-breaker between near-equal players."""
    per_week = gap / max(weeks_left, 1)  # points a week you need to make up
    if gap <= 0:
        return {"max_differentials": MAX_DIFFERENTIALS, "risk": -0.1}
    return {"max_differentials": MAX_DIFFERENTIALS, "risk": round(MAX_RISK * min(1.0, per_week / 6), 2)}


ACTIVE_WEEKS = 4  # no transfer in this many weeks = stopped playing
OUT_OF_REACH = 0.5  # weight for an active rival you would need over 5 points a week to catch


def is_active(history, last_gw, weeks=ACTIVE_WEEKS, chips=()):
    # history: entry/{id}/history/ "current". Wildcard and free hit weeks show 0 transfers there, so check chips too
    if any(c["event"] > last_gw - weeks for c in chips):
        return True
    recent = [h for h in history if h["event"] > last_gw - weeks]
    return any(h["event_transfers"] > 0 for h in recent)


def rival_weight(active, total, my_total, weeks_left):
    """How much a rival's picks matter. Stopped teams don't count, a far-ahead leader counts OUT_OF_REACH, the rest fully."""
    if not active:
        return 0.0
    if total - my_total > 5 * max(weeks_left, 1):
        return OUT_OF_REACH
    return 1.0


def ownership_from_picks(all_picks, weights=None):
    # only fielded players count (bench boost benches have multiplier 1); weights default to 1 per rival
    own, cap = {}, {}
    weights = weights or [1.0] * len(all_picks)
    for picks, w in zip(all_picks, weights, strict=False):
        for p in picks:
            if p["multiplier"] > 0:
                own[p["element"]] = own.get(p["element"], 0) + w
            if p["is_captain"]:
                cap[p["element"]] = cap.get(p["element"], 0) + w
    return own, cap


def real_picks(entry, gw, fetch=None):
    """A rival's squad going into the next week. A free hit team is gone after one week, so use the week before."""
    fetch = fetch or get
    data = fetch(f"entry/{entry}/event/{gw}/picks/")
    while data.get("active_chip") == "freehit" and gw > 1:
        gw -= 1
        data = fetch(f"entry/{entry}/event/{gw}/picks/")
    return data["picks"]


def chips_left(chip_rules, used, gw):
    # used: [{"name", "event"}]; a chip is back once its second-half window opens
    return [c["name"] for c in chip_rules if c["start_event"] <= gw <= c["stop_event"]
            and not any(u["name"] == c["name"] and c["start_event"] <= u["event"] <= c["stop_event"] for u in used)]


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
    next_gw = min(last_gw + 1, 38)
    weeks_left = 38 - last_gw
    hist = {r["entry"]: get(f"entry/{r['entry']}/history/") for r in rivals}
    weights = [rival_weight(is_active(hist[r["entry"]]["current"], last_gw, chips=hist[r["entry"]]["chips"]),
                            r["total"], me["total"], weeks_left)
               for r in rivals]
    if not any(weights):
        weights = [1.0] * len(rivals)
    own, cap = ownership_from_picks([real_picks(r["entry"], last_gw) for r in rivals], weights)
    teams = [dict(name=r["entry_name"], total=r["total"], weight=w,
                  chips=chips_left(boot["chips"], hist[r["entry"]]["chips"], next_gw))
             for r, w in zip(rivals, weights, strict=False)]
    n = sum(weights)  # ownership is a weighted share; the report counts "of n rivals" in weight units (see planner)
    leader = max(r["total"] for r in rivals) if rivals else me["total"]
    out = dict(league=cfg["league_id"], gameweek=last_gw, rivals=n, my_total=me["total"], leader_total=leader,
               gap=leader - me["total"], weeks_left=weeks_left, teams=teams,
               ownership={str(k): v / n for k, v in own.items()},
               captaincy={str(k): v / n for k, v in cap.items()},
               **risk_settings(leader - me["total"], weeks_left))
    json.dump(out, open("data/rivals.json", "w"), indent=1)
    print("Rival weights: " + ", ".join(f"{t['name']} {t['weight']}" for t in teams))
    print(f"Saved data/rivals.json: {n} weighted rivals, {out['gap']} pts behind first with {weeks_left} weeks left "
          f"-> up to {out['max_differentials']} differentials, risk {out['risk']}")


if __name__ == "__main__":
    main()
