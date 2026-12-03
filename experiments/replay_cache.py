"""Build the GW-by-GW replay feature tables once, so model ideas can be scored fast on this season.

    PYTHONPATH=. .venv/bin/python -m experiments.replay_cache [first_gw] [last_gw]

Saves data/replays/cache.pkl = dict(past=<past-season rows with features>, feats=[...], extra=[...],
weeks={t: <this season's rows as known before GW t's deadline, future rows carry actual points in 'actual'>}).
Use experiments.replay_lab to train / score on it."""
import copy
import pickle
import sys

import numpy as np
import pandas as pd

from experiments.harness import extra_features
from fpl import model as M

first, last = (int(a) for a in (sys.argv[1:3] if len(sys.argv) > 2 else (1, 13)))
past = pd.concat([M.load_past(s) for s in M.PAST_SEASONS], ignore_index=True)
deadline = {e["id"]: pd.Timestamp(e["deadline_time"]) for e in M.boot["events"]}
real_boot = copy.deepcopy(M.boot)
M.boot["elements"] = [dict(e, news_added=None, news="") for e in real_boot["elements"]]
raw = M.load_current()
actual = raw[raw["future"] != True][["element", "GW", "fixture", "total_points", "minutes"]]  # noqa: E712
actual = actual.rename(columns={"total_points": "actual", "minutes": "actual_minutes"})
weeks, past_feat = {}, None
for t in range(first, last + 1):
    M.boot["elements"] = [dict(e, news_added=e["news_added"] if e.get("news_added") and
                               pd.Timestamp(e["news_added"]) < deadline[t] else None)
                          for e in real_boot["elements"]]
    cur = M.load_current()
    cur = cur[cur["future"] != True].copy()  # noqa: E712
    fut = cur["GW"] >= t
    cur.loc[fut, [c for c in M.STATS if c in cur]] = np.nan
    cur["future"] = fut
    d, feats = M.add_features(pd.concat([past, cur], ignore_index=True))
    d, extra = extra_features(d)
    if past_feat is None:
        past_feat = d[d.season != M.CURRENT_SEASON].copy()
    c = d[d.season == M.CURRENT_SEASON].merge(actual, on=["element", "GW", "fixture"], how="left")
    weeks[t] = c
    print(f"GW{t} cached", flush=True)
pickle.dump(dict(past=past_feat, feats=feats, extra=extra, weeks=weeks), open("data/replays/cache.pkl", "wb"))
