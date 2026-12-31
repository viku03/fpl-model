"""One-week teams on past seasons, scored on actual points: bench places, differential cap and risk setting.

Each week starts from the same £100m, so settings are compared on identical weeks (a season replay drifts apart
after one different choice). Rivals are 7 made-up teams drawn from real FPL ownership before that deadline.

    PYTHONPATH=. .venv/bin/python -m experiments.exp_risk"""
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments.backtest import BASE, SHORT, score
from fpl import model as M
from fpl.rivals import ownership_from_picks
from fpl.solver import solve

SEASONS = ["2024-25", "2025-26"]
DRAWS = 3
OUT = "data/replays/exp_risk.pkl"
S4, S2 = [0.4, 0.1, 0.01, 0.01], [0.2, 0.05, 0.005, 0.005]
new = lambda risk, cap, slots=S4, capt=True: dict(slots=slots, old_cap=False, risk=risk, cap=cap, capt=capt)
CONFIGS = {
    "old code, risk 1 cap 6": dict(slots=None, old_cap=True, risk=1.0, cap=6, capt=True),
    "slots .4, old cap": dict(slots=S4, old_cap=True, risk=1.0, cap=6, capt=True),
    "slots .2, old cap": dict(slots=S2, old_cap=True, risk=1.0, cap=6, capt=True),
    "slots .2, XI cap": new(1.0, 6, S2),
    "risk 1 cap 6": new(1.0, 6), "risk 1 cap 3": new(1.0, 3), "risk 1 no cap": new(1.0, 11),
    "risk .5 cap 6": new(0.5, 6), "risk .5 cap 3": new(0.5, 3), "risk .5 no cap": new(0.5, 11),
    "risk .25 cap 6": new(0.25, 6), "risk 0 cap 6": new(0.0, 6), "risk 0 cap 3": new(0.0, 3),
    "risk 0 cap 1": new(0.0, 1), "risk 0 no cap": new(0.0, 11),
    "risk 1 cap 6, plain captain": new(1.0, 6, capt=False), "risk .5 cap 6, plain captain": new(0.5, 6, capt=False),
}


def prepare():
    d, feats, _ = pickle.load(open("data/features.pkl", "rb"))
    feats = [c for c in d.columns if c in set(feats)]
    hist = d[~d["future"] & d["total_points"].notna()]
    out = {}
    for s in SEASONS:
        te = hist[hist.season == s]
        p = M.train_haul(hist[hist.season < s], feats).predict(te[feats])
        haul = te.assign(p=p).groupby(["element", "GW"])["p"].apply(lambda q: 1 - np.prod(1 - q)).unstack().fillna(0)
        raw = M.load_past(s)
        out[s] = (haul, raw.groupby(["element", "GW"])["selected"].first().unstack().fillna(0))
    return out


def draw_rivals(rng, pos, own, pred, n=7):
    teams = []
    live = [i for i in own.index if pred.get(i, 0) > 1.5 and own[i] > 0 and i in pos]
    for _ in range(n):
        xi = []
        for k, cnt in ((1, 1), (2, 4), (3, 4), (4, 2)):
            ids = [i for i in live if pos[i] == k]
            w = own[ids].values ** 1.5
            xi += list(rng.choice(ids, cnt, replace=False, p=w / w.sum()))
        w = np.array([pred[i] ** 4 for i in xi])
        teams.append((xi, rng.choice(xi, p=w / w.sum())))
    return teams


def run_week(job):
    season, t, haul, sel = job
    data = pickle.load(open(f"data/backtest_{season}.pkl", "rb"))
    actual = {k: data["actual"][k].to_dict() for k in ("pts", "mins")}
    info, (pred, price, teams, _) = data["info"], data["weeks"][t]
    pred = pred.iloc[:, :1].copy()
    pred.columns = [f"gw{t}"]
    ids = list(pred.index)
    club = [SHORT.get(teams.get(i, info.team.get(i)), teams.get(i, info.team.get(i))) for i in ids]
    players = pd.DataFrame({"pos": info.pos.reindex(ids).values, "club": club,
                            "price": price.reindex(ids).fillna(4.5).values}, index=ids)
    pos = players.pos.to_dict()
    haul = pd.DataFrame({f"gw{t}": haul.reindex(ids).fillna(0)})
    cfg = dict(BASE, end_value_weeks=0, solver_gap=0)
    base = solve(pred, players, {}, 100.0, 1, {}, cfg, free_first=True, time_limit=60).weeks[0]
    owned = {i: players.price[i] for i in base.squad}
    rows = []
    for r in range(DRAWS):
        rng = np.random.default_rng([int(season[:4]), t, r])
        rv = draw_rivals(rng, pos, sel.reindex(ids).fillna(0), pred.iloc[:, 0].to_dict())
        pts = [sum(actual["pts"].get((i, t), 0) for i in xi) + actual["pts"].get((c, t), 0) for xi, c in rv]
        own, cap = ownership_from_picks([[dict(element=i, multiplier=1, is_captain=i == c) for i in xi] for xi, c in rv])
        for name, c in CONFIGS.items():
            rivals = dict(ownership={i: v / 7 for i, v in own.items()}, risk=c["risk"], max_differentials=c["cap"],
                          captaincy={i: v / 7 for i, v in cap.items()} if c["capt"] else dict.fromkeys(ids, 1.0),
                          owned_by_at_most=1 / 7)
            try:
                w = solve(pred, players, owned, base.bank, 1, {"freehit": [(1, 38)]},
                          dict(cfg, free_hit_bench_slots=c["slots"], free_hit_cap_counts_bench=c["old_cap"]),
                          active={"freehit"}, haul=haul, rivals=rivals, time_limit=60).weeks[0]
            except RuntimeError as e:  # the old cap can leave no legal squad
                print(season, t, r, name, e, flush=True)
                continue
            w._pos = pos
            xi_only = sum(actual["pts"].get((i, t), 0) for i in w.xi)
            rows.append(dict(season=season, gw=t, draw=r, cfg=name, pts=score(w, t, actual), xi=xi_only, pred=w.points,
                             diffs=sum(own.get(i, 0) <= 1 for i in w.xi), rivals=pts))
    return rows


if __name__ == "__main__":
    haul_sel = prepare()
    jobs = [(s, t, haul_sel[s][0].get(t), haul_sel[s][1].get(t)) for s in SEASONS for t in range(2, 39)]
    jobs = [j for j in jobs if j[2] is not None]
    with Pool(7) as pool:
        rows = [r for part in pool.imap_unordered(run_week, jobs) for r in part]
    assert len({(r["season"], r["gw"]) for r in rows}) == len(jobs)
    pickle.dump(pd.DataFrame(rows), open(OUT, "wb"))
    print("saved", len(rows))
