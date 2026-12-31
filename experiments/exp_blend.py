"""Main model, simple model (fpl/simple.py) or a blend? Same weeks, only what was known before each deadline.

    PYTHONPATH=. .venv/bin/python -m experiments.exp_blend preds 2024-25   # saves data/backtest_<season>_simple/_blend.pkl
    PYTHONPATH=. .venv/bin/python -m experiments.exp_blend score           # error by share of the simple model
    PYTHONPATH=. .venv/bin/python -m experiments.exp_blend replay          # planner replays, 8 weeks from each start

Needs data/backtest_<season>.pkl from experiments/backtest.py. The simple model is trained on earlier seasons only."""
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from fpl import model as M
from fpl import simple

SEASONS, HORIZON = ("2024-25", "2025-26"), 6
load = lambda s, k="": pickle.load(open(f"data/backtest_{s}{k}.pkl", "rb"))


def build(season):
    odds = pd.read_csv("data/odds_goals.csv")
    seasons = [s for s in M.PAST_SEASONS if s <= season]
    d = simple.add_form(simple.prepare(pd.concat([M.load_past(s) for s in seasons], ignore_index=True), odds))
    d["deadline_gw"] = d["GW"]
    past, cur = d[d.season < season], d[d.season == season].sort_values(["GW", "kickoff_time"])
    match = cur.drop_duplicates(["fixture", "was_home"])[["season", "team", "opp", "was_home", "fixture", "GW"]]
    home = match[match.was_home == 1]
    week = {(a, b): g for a, b, g in zip(M.key(home.team), M.key(home.opp), home.GW, strict=True)}
    played = np.array([week.get(p, 99) for p in zip(odds.home, odds.away, strict=True)])
    asks = []
    for t in range(1, 39):
        # his next row holds his form and the crowd's numbers as they were at deadline t
        now = cur[cur.GW >= t].groupby("element")[simple.FORM + ["price", "owned", "bought", "sold", "code"]].first()
        q = cur[cur.GW.between(t, t + HORIZON - 1)][["season", "element", "pos", "GW", "fixture", "was_home", "kickoff_time"]]
        m, _ = M.odds_features(match[match.GW.between(t, t + HORIZON - 1)].drop(columns="GW").reset_index(drop=True),
                               odds[(odds.season < season) | ((odds.season == season) & (played <= t))])
        m = m.rename(columns={"odds_team_goals": "goals_for", "odds_opp_goals": "goals_against"})
        asks.append(q.join(now, on="element").merge(m[["fixture", "was_home", "goals_for", "goals_against"]],
                                                    on=["fixture", "was_home"]).assign(deadline_gw=t))
    ask = pd.concat(asks, ignore_index=True)
    ask["simple"] = simple.fit_predict(pd.concat([past, ask], ignore_index=True), len(past))
    old = load(season)
    for name, share in (("_simple", 1.0), ("_blend", M.SHARE)):
        weeks = {}
        for t, (p, *rest) in old["weeks"].items():
            s = ask[ask.deadline_gw == t].pivot_table(index="element", columns="GW", values="simple", aggfunc="sum")
            weeks[t] = (share * s.reindex(index=p.index, columns=p.columns).fillna(0) + (1 - share) * p, *rest)
        pickle.dump(dict(old, weeks=weeks), open(f"data/backtest_{season}{name}.pkl", "wb"))
    print(f"{season}: saved the simple model and the {M.SHARE:.0%} blend")


def score():
    rows = []
    for s in SEASONS:
        a, b = load(s), load(s, "_simple")
        for t in range(1, 39):
            p, q = a["weeks"][t][0], b["weeks"][t][0]
            for g in p:
                y = a["actual"].pts.reindex([(i, g) for i in p.index]).to_numpy()
                rows.append(pd.DataFrame(dict(season=s, t=t, ahead=g - t + 1, main=p[g].values, simple=q[g].values, y=y)))
    d = pd.concat(rows).dropna()
    d = d[(d.main + d.simple) / 2 >= 2]
    share = [0, 0.3, 0.5, 0.6, 0.7, 0.8, 1]
    print("Squared error by the simple model's share (players predicted 2+)")
    print(pd.DataFrame({w: d.assign(e=(w * d.simple + (1 - w) * d.main - d.y) ** 2).groupby(["season", "ahead"]).e.mean()
                        for w in share}).round(3).to_string())


def one(job):
    name, season, start = job
    os.environ["BT_PREDS"] = name
    from experiments import exp_bench
    exp_bench.CONFIGS["blend"] = {"hit_bar": 8, "bench_weight": 0.0}
    return pd.DataFrame(exp_bench.run(("bench", season, start, "blend"))).assign(model=name or "main")


def replay(names=("", "_simple", "_blend")):
    with Pool(6) as pool:
        r = pd.concat(pool.imap_unordered(one, [(n, s, t) for t in range(1, 32) for s in SEASONS for n in names]))
    r.to_pickle("data/replays/exp_blend.pkl")
    print(r.groupby("model")[["pts", "xi", "cap", "subs", "hits", "pred"]].mean().round(2).to_string())
    print(r.groupby(["season", "model"]).pts.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    {"preds": lambda: [build(s) for s in sys.argv[2:] or SEASONS], "score": score, "replay": replay}[sys.argv[1]]()
