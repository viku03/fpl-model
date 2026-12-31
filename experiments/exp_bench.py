"""Strong bench or strong 11? Fresh £100m squads, 8 weeks each, no chips, scored on actual points.

A full season replay is one long path: chips move and every difference snowballs (the same settings gave 1971 and
2180). Here each setting gets the same 30 starting weeks, and the score is split into XI, subs, captain and hits.

    PYTHONPATH=. .venv/bin/python -m experiments.exp_bench          # bench, end value and hits
    PYTHONPATH=. .venv/bin/python -m experiments.exp_bench combos   # the winners together
    PYTHONPATH=. .venv/bin/python -m experiments.exp_bench chips    # chip bars, half a season per start"""
import pickle
import sys
from multiprocessing import Pool

import pandas as pd

from experiments.backtest import BASE, BOOT, SHORT, preds_path, score
from fpl.solver import chip_windows, solve
from fpl.state import selling_price

SEASONS, STARTS, WEEKS = ["2024-25", "2025-26"], range(2, 32, 2), 8
CONFIGS = {
    "now": {},
    "bench 0%": {"bench_weight": 0.0},
    "bench 20%": {"bench_weight": 0.2},
    "bench 30%": {"bench_weight": 0.3},
    "slots 40/10/1/1": {"bench_slots": [0.4, 0.1, 0.01, 0.01]},
    "best 13 (30/30/0/0)": {"bench_slots": [0.3, 0.3, 0.0, 0.0]},
    "end value on XI": {"end_value_xi": True},
    "end XI + best 13": {"end_value_xi": True, "bench_slots": [0.3, 0.3, 0.0, 0.0]},
    "end XI + bench 0%": {"end_value_xi": True, "bench_weight": 0.0},
    "no end value": {"end_value_weeks": 0},
    # planning with a dearer hit only changes the decisions: the score always takes the real 4
    "hit counted as 6": {"hit_cost": 6},
    "hit counted as 8": {"hit_cost": 8},
    "no hits": {"hit_cost": 50},
    "transfer cost 2": {"transfer_cost": 2.0},
}
COMBOS = {"now": {}}
for _hit in (8, 12, 50):
    COMBOS[f"hit {_hit}"] = {"hit_cost": _hit}
    COMBOS[f"hit {_hit}, bench 0%"] = {"hit_cost": _hit, "bench_weight": 0.0}
    COMBOS[f"hit {_hit}, end 0"] = {"hit_cost": _hit, "end_value_weeks": 0}
    COMBOS[f"hit {_hit}, end XI"] = {"hit_cost": _hit, "end_value_xi": True}
    COMBOS[f"hit {_hit}, end XI, bench 0%"] = {"hit_cost": _hit, "end_value_xi": True, "bench_weight": 0.0}
_bars = lambda wc, fh, bb, tc: {"hit_bar": 8, "bench_weight": 0.0, "chip_reserve_points": dict(wildcard=wc, freehit=fh, bboost=bb, **{"3xc": tc})}
CHIP_BARS = {"now": _bars(10, 10, 6, 8), "wildcard 20": _bars(20, 10, 6, 8), "wildcard 30": _bars(30, 10, 6, 8),
             "all x2": _bars(20, 20, 12, 12), "wildcard 30, rest x2": _bars(30, 20, 12, 12)}
# which: configs, starts, weeks per start, chips allowed
RUNS = {"bench": (CONFIGS, STARTS, WEEKS, False), "combos": (COMBOS, STARTS, WEEKS, False),
        "chips": (CHIP_BARS, (1, 3, 20, 22), 19, True)}


def run(job):
    which, season, start, name = job
    configs, _, weeks, use_chips = RUNS[which]
    end = min(start + weeks, 39) if not use_chips else (20 if start < 20 else 39)  # chips: to the end of that half
    # a fixed gap instead of a clock: results don't depend on how busy the machine is
    cfg = dict(BASE, hit_bar=None, bench_weight=0.1, solver_gap=0.003 if use_chips else 0.001, solver_threads=1)
    cfg.update(configs[name])
    cfg["hit_bar"] = cfg["hit_bar"] or cfg["hit_cost"]
    data = pickle.load(open(preds_path(season), "rb"))
    actual = {k: data["actual"][k].to_dict() for k in ("pts", "mins")}
    info = data["info"]
    owned, bank, ft, used, rows = {}, 100.0, 1, [], []
    for t in range(start, end):
        pred, price, teams, _ = data["weeks"][t]
        pred = pred.iloc[:, :cfg["horizon"]].copy()
        pred.columns = [f"gw{g}" for g in pred.columns]
        ids = sorted(set(pred.index) | set(owned))
        club = [teams.get(i, info.team.get(i)) for i in ids]
        players = pd.DataFrame({"pos": info.pos.reindex(ids).values, "club": [SHORT.get(c, c) for c in club],
                                "price": price.reindex(ids).fillna(4.5).values}, index=ids)
        sell = {i: selling_price(round(p * 10), round(players.price[i] * 10)) / 10 for i, p in owned.items()}
        windows = chip_windows(BOOT["chips"], used, t) if use_chips else {}
        plan = solve(pred, players, sell, bank, ft, windows, cfg, time_limit=120, free_first=t == start)
        w = plan.weeks[0]
        w._pos = players.pos.to_dict()
        pts, mins = (lambda i: actual["pts"].get((i, t), 0)), (lambda i: actual["mins"].get((i, t), 0))  # noqa: B023
        xi, total = sum(pts(i) for i in w.xi), score(w, t, actual)
        cap = pts(w.captain if mins(w.captain) > 0 else w.vice)
        rows.append(dict(season=season, start=start, gw=t, cfg=name, pts=total, xi=xi, cap=cap, hits=-4 * w.hits,
                         subs=total - xi - cap + 4 * w.hits, pred=w.points, noshow=sum(mins(i) == 0 for i in w.xi),
                         xi_cost=sum(players.price[i] for i in w.xi), bench_cost=sum(players.price[i] for i in w.bench),
                         bench_pred=sum(pred.iloc[:, 0].get(i, 0) for i in w.bench), moves=len(w.ins) if t > start else 0,
                         chip=w.chip, proven=plan.status == "Optimal"))
        if w.chip:
            used.append({"name": w.chip, "gw": t})
        if w.chip == "freehit":
            if t == start:
                raise RuntimeError("free hit in a start week leaves no real squad")
            continue  # squad, bank and saved transfers come back as they were
        if t == start:
            owned = {i: players.price[i] for i in w.squad}
        else:
            for i in w.outs:
                owned.pop(i)
            owned.update({i: players.price[i] for i in w.ins})
        bank = w.bank
        if w.chip == "wildcard" and t > start:
            continue
        ft = 1 if t == start else min(5, max(0, ft - (len(w.ins) - w.hits)) + 1)
    return rows


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "bench"
    configs, starts, _, _ = RUNS[which]
    jobs = [(which, s, t, n) for s in SEASONS for t in starts for n in configs]
    with Pool(7) as pool:
        r = pd.DataFrame([x for part in pool.imap_unordered(run, jobs, chunksize=1) for x in part])
    assert r.groupby(["season", "start", "cfg"]).ngroups == len(jobs)
    pickle.dump(r, open(f"data/replays/exp_{which}.pkl", "wb"))
    cols = ["pts", "xi", "subs", "cap", "hits", "pred", "noshow", "xi_cost", "bench_cost", "bench_pred", "moves"]
    print(r.groupby("cfg", sort=False)[cols].mean().round(2).loc[list(configs)].to_string())
    print("not proven within the gap:", (~r.proven).sum(), "of", len(r))
    runs = r.groupby(["season", "start", "cfg"]).pts.mean().unstack("cfg")
    d = runs.sub(runs["now"], axis=0)
    by = d.groupby("season").mean().T
    by["all"], by["se"], by["better"] = d.mean(), d.std() / len(d) ** 0.5, (d > 0).sum()
    print("\nPoints a week vs now, over", len(d), "starts\n" + by.round(2).loc[list(configs)].to_string())
    if which == "chips":
        print("\nWeek each chip was played")
        print(r[r.chip.notna()].pivot_table(index=["cfg", "chip"], columns=["season", "start"], values="gw").to_string())
        print((d * 1).round(1).T.to_string())
