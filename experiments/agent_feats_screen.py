# ruff: noqa: E701, E702  (quick experiment script)
import sys
import numpy as np
from experiments.replay_lab import load, run
from fpl import model as M

c = load()
F = c["feats"]
X = c["extra"]
W = [2, 5, 8, 11, 13] if len(sys.argv) < 3 else list(range(1, 14))
plain = lambda tr, f: M.Ensemble(tr, f)


def wfit(fn):
    return lambda tr, f: M.Ensemble(tr, f, fn(tr))


SW = {"2022-23": 0.5, "2023-24": 0.75, "2024-25": 1.0, "2025-26": 1.25}
results_cols = [
    f for f in F if f.startswith(("total_points_r", "total_points_std", "goals_scored_", "assists_", "venue_total"))
]
sub = [x for x in X if x.startswith("exp_") or "p90" in x]
V = {
    "base": (plain, F, None),
    "extra_all": (plain, F + X, None),
    "extra_sub": (plain, F + sub, None),
    "no_value": (plain, [f for f in F if f != "value"], None),
    "no_prior": (plain, [f for f in F if not f.startswith("prior_")], None),
    "no_venue": (plain, [f for f in F if not f.startswith("venue_")], None),
    "no_results": (plain, [f for f in F if f not in results_cols], None),
    "no_results+sub": (plain, [f for f in F if f not in results_cols] + sub, None),
    "drop2223": (plain, F, lambda tr, t: tr[tr.season != "2022-23"]),
    "recency_w": (wfit(lambda tr: tr.season.map(SW).fillna(2.0).values), F, None),
    "cur_x3": (wfit(lambda tr: np.where(tr.season.isin(SW), 1.0, 3.0)), F, None),
}
for k in sys.argv[1].split(","):
    fit, feats, tf = V[k]
    print(run(c, fit, feats, label=k, weeks=W, train_filter=tf), flush=True)
