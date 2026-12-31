"""How did our predictions do against FPL's own expected points (ep_next) and the actual scores? Free benchmark.

    .venv/bin/python -m fpl.benchmark          # every finished gameweek with both numbers saved

Ours: the last data/history/pred-gw<N>-<time>.csv made before that deadline. FPL's: ep_next in the last
data/snapshots/players.csv row for each player seen before the deadline (fpl/snapshot.py). Actual points come from
the per-player histories in data/es. Same scores as the replay: MAE, the top-50's predicted vs actual, how often a
5+ call came true, and the actual points of each side's best XI."""
import glob
import json
import os

import numpy as np
import pandas as pd

from experiments.harness import best_xi_points


def actual_points():
    rows = [(h["element"], h["round"], h["total_points"], h["minutes"])
            for p in glob.glob("data/es/*.json") for h in json.load(open(p))["history"]]
    a = pd.DataFrame(rows, columns=["element", "GW", "pts", "mins"])
    return a.groupby(["element", "GW"]).sum()


def ours(gw, deadline):
    stamp = lambda f: pd.to_datetime(os.path.basename(f)[len(f"pred-gw{gw}-"):-4], format="%Y-%m-%dT%H%MZ", utc=True)
    files = [f for f in glob.glob(f"data/history/pred-gw{gw}-*.csv") if stamp(f) < deadline]
    return pd.read_csv(max(files), index_col=0)["pred"] if files else None


def fpl_ep(gw, deadline, snaps):
    s = snaps[(snaps.event == gw) & (snaps.seen < deadline)].sort_values("seen").groupby("id").last()
    return s["ep_next"].astype(float) if len(s) else None


def score(pred, act, pos):
    df = pd.DataFrame({"pred": pred}).join(act, how="inner").join(pos)
    df.index.name = "element"
    df = df.rename(columns={"pts": "total_points"}).assign(season="s", GW=0)
    top = df.sort_values("pred", ascending=False).head(50)
    calls = df[df.pred >= 5]
    return dict(players=len(df), mae=round(np.abs(df.pred - df.total_points).mean(), 3),
                top50_pred=round(top.pred.mean(), 2), top50_actual=round(top.total_points.mean(), 2),
                hit5=round((calls.total_points >= 5).mean(), 3) if len(calls) else np.nan,
                best_xi=best_xi_points(df.reset_index()))


def main():
    boot = json.load(open("data/boot.json"))
    pos = pd.Series({e["id"]: e["element_type"] for e in boot["elements"]}, name="pos")
    if not os.path.exists("data/snapshots/players.csv"):
        raise SystemExit("No snapshots yet: fpl/snapshot.py saves FPL's ep_next before each deadline")
    snaps = pd.read_csv("data/snapshots/players.csv")
    snaps["seen"] = pd.to_datetime(snaps.seen.str.replace("Z", "+00:00"))
    act = actual_points()
    out = []
    for e in boot["events"]:
        if not e.get("finished"):
            continue
        dl = pd.Timestamp(e["deadline_time"])
        a = act.xs(e["id"], level="GW") if e["id"] in act.index.get_level_values("GW") else None
        o, f = ours(e["id"], dl), fpl_ep(e["id"], dl, snaps)
        if a is None or o is None or f is None:
            continue
        both = o.index.intersection(f.index)  # same players for a fair comparison
        out += [dict(GW=e["id"], who="ours", **score(o[both], a, pos)),
                dict(GW=e["id"], who="FPL ep_next", **score(f[both], a, pos))]
    if not out:
        print("Nothing to compare yet: needs a finished gameweek with our prediction and an FPL snapshot from before"
              " its deadline (the first will be GW14).")
        return
    r = pd.DataFrame(out)
    print(r.to_string(index=False))
    print("\nAverage per gameweek:")
    print(r.groupby("who")[["mae", "top50_pred", "top50_actual", "hit5", "best_xi"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
