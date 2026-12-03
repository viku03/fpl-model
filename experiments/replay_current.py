"""Replay this season from GW9: predict each week with only what was known before its deadline, score on actual points.

    PYTHONPATH=. .venv/bin/python -m experiments.replay_current [first_gw] [last_gw]

Works on old and new versions of fpl/model.py (run it from a checkout of each), then score both with
experiments/replay_score.py. Injury flags dated after a deadline are hidden from that week."""
import copy
import os
import pickle
import sys

import numpy as np
import pandas as pd

from fpl import model as M

first, last = (int(a) for a in (sys.argv[1:3] if len(sys.argv) > 2 else (9, 13)))
past = pd.concat([M.load_past(s) for s in M.PAST_SEASONS], ignore_index=True)
calib = pickle.load(open("data/calibration.pkl", "rb"))
deadline = {e["id"]: pd.Timestamp(e["deadline_time"]) for e in M.boot["events"]}
real_boot = copy.deepcopy(M.boot)
# actual points, never blanked: load with no flags at all
M.boot["elements"] = [dict(e, news_added=None, news="") for e in real_boot["elements"]]
raw = M.load_current()
actual = raw[raw["future"] != True][["element", "GW", "fixture", "total_points", "minutes"]].copy()  # noqa: E712
rows = []
for t in range(first, last + 1):
    # hide flags set after this deadline
    M.boot["elements"] = [dict(e, news_added=e["news_added"] if e.get("news_added") and
                               pd.Timestamp(e["news_added"]) < deadline[t] else None)
                          for e in real_boot["elements"]]
    cur = M.load_current()
    cur = cur[cur["future"] != True].copy()  # noqa: E712  (played matches only)
    fut = cur["GW"] >= t
    cur.loc[fut, [c for c in M.STATS if c in cur]] = np.nan
    cur["future"] = fut
    d, feats = M.add_features(pd.concat([past, cur], ignore_index=True))
    feats = [f for f in feats if f not in os.environ.get("DROP", "").split(",")]  # feature experiments
    hist = d[~d["future"] & d["total_points"].notna()]
    model = M.Ensemble(hist, feats)
    te = d[d["future"] & (d.season == M.CURRENT_SEASON)].copy()
    te["pred"] = M.calibrate(calib, model.predict(te[feats]), te["pos"])
    te = te.drop(columns="total_points").merge(actual, on=["element", "GW", "fixture"], suffixes=("", "_act"))
    te["ahead"] = te["GW"] - t
    te["season"] = M.CURRENT_SEASON
    rows.append(te[["element", "GW", "fixture", "ahead", "pos", "pred", "total_points", "minutes_r3", "season"]].assign(t=t))
    print(f"GW{t} done", flush=True)

r = pd.concat(rows)
r.to_csv(sys.argv[3] if len(sys.argv) > 3 else "data/replay_current.csv", index=False)
