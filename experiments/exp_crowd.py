"""Crowd signal: managers' net transfers and ownership before each deadline (official FPL per-round history).

Training rows use their own round's values (known at that deadline). For prediction from week t, every future row
gets the player's GW t values, the last ones known before that deadline. python -m experiments.exp_crowd [names]"""
import sys

import pandas as pd

from experiments.harness import evaluate
from experiments.harness import load as hload
from experiments.replay_lab import load, predictions, score
from fpl import model as M

SHARE = False
F = ["crowd_net", "crowd_in", "crowd_out", "crowd_own", "crowd_net_r3"]


def crowd(d):
    d = d.copy()
    for c in ("transfers_balance", "transfers_in", "transfers_out", "selected"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    tot = d.groupby(["season", "GW"])["selected"].transform("sum").clip(lower=1) / 15  # ~ number of managers
    allin = d.groupby(["season", "GW"])["transfers_in"].transform("sum").clip(lower=1) / 100
    if SHARE:  # share of all transfers made so far: same scale on a Friday as at the deadline
        tot = allin
    d["crowd_net"] = d["transfers_balance"] / tot * 100  # % of managers buying (net) before this deadline
    d["crowd_in"] = d["transfers_in"] / tot * 100
    d["crowd_out"] = d["transfers_out"] / tot * 100
    d["crowd_own"] = d["selected"] / (d.groupby(["season", "GW"])["selected"].transform("sum").clip(lower=1) / 15) * 100
    d = d.sort_values(["season", "element", "kickoff_time"])
    d["crowd_net_r3"] = d.groupby(["season", "element"])["crowd_net"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    return d


def known_at(w, t):
    # future rows of week t: values from the player's GW t row (one per player; double GW -> first)
    w = crowd(w)
    now = w[w.GW == t].groupby("element")[F].first()
    fut = w["future"]
    w.loc[fut, F] = now.reindex(w.loc[fut, "element"]).values
    return w


if __name__ == "__main__":
    which = sys.argv[1:] or ["replay", "past"]
    if "share" in which:
        SHARE = True
    if "replay" in which:
        c = load()
        c["past"] = crowd(c["past"])
        c["weeks"] = {t: known_at(w, t) for t, w in c["weeks"].items()}
        for name, f in (("crowd_all", c["feats"] + F), ("crowd_net_own", c["feats"] + ["crowd_net", "crowd_own"])):
            r = predictions(c, lambda tr, f: M.Ensemble(tr, f), f)
            r.to_pickle(f"data/replays/{name}.pkl")
            print(name, score(r, name), flush=True)
    if "past" in which:
        d, feats, _ = hload()
        d = crowd(d)
        m = lambda tr, f: M.Ensemble(tr, f)
        for name, f in (("base", feats), ("crowd_all", feats + F), ("crowd_net_own", feats + ["crowd_net", "crowd_own"])):
            r = evaluate(d, f, m, label=name)
            print(name, "mean", r[["mae", "spearman", "top50", "bestxi"]].mean().round(4).to_dict(), flush=True)
