"""The optimisation behind planner.py: transfers, hits, XI, captain and chips over several weeks."""
from dataclasses import dataclass, field

import pandas as pd
import pulp

POS_N = {1: 2, 2: 5, 3: 5, 4: 3}
XI_RANGE = {1: (1, 1), 2: (3, 5), 3: (2, 5), 4: (1, 3)}
CHIPS = ["wildcard", "freehit", "bboost", "3xc"]


@dataclass
class Week:
    gw: int
    chip: str | None
    squad: list          # real squad after this week's transfers
    playing: list        # squad that plays (the free hit squad when free hit is on)
    xi: list
    bench: list          # in autosub order, keeper last
    captain: int
    vice: int
    ins: list
    outs: list
    hits: int
    free_transfers: int  # available at the start of this week
    bank: float
    points: float        # predicted, after captain, chips and hits


@dataclass
class Plan:
    status: str
    weeks: list = field(default_factory=list)


def chip_windows(chip_rules, chips_used, g0):
    windows = {}
    for c in chip_rules:
        used = any(u["name"] == c["name"] and c["start_event"] <= u["gw"] <= c["stop_event"] and u["gw"] < g0
                   for u in chips_used)
        if not used:
            windows.setdefault(c["name"], []).append((c["start_event"], c["stop_event"]))
    return windows


def solve(pred, players, owned, bank0, ft0, windows, cfg, active=(), time_limit=None, free_first=False,
          haul=None, rivals=None):
    """pred: DataFrame (index player id, columns gw<N>) of predicted points.
    players: DataFrame (index player id) with pos (1-4), club, price.
    owned: {player id: selling price} for your 15. active: chips already played this week.
    free_first: unlimited free transfers in the first week (building a squad from scratch).
    haul: DataFrame like pred with each player's chance of a big score (10+).
    rivals: {"ownership": {id: share of rivals}, "captaincy": {...}, "risk": float,
             "max_differentials": int, "owned_by_at_most": share} for mini-league differentials."""
    gws = [int(c[2:]) for c in pred.columns]
    g0 = gws[0]
    pts = lambda i, g: float(pred.at[i, f"gw{g}"]) if i in pred.index else 0.0
    active = set(active)

    # candidate pool: your squad plus the best players per position over the horizon
    allowed = players[~players["club"].isin(cfg["banned_teams"])]
    total = pred.reindex(allowed.index).fillna(0).sum(axis=1)
    pool = set(owned)
    for k in POS_N:
        pool |= set(total[allowed["pos"] == k].nlargest(cfg["players_per_position"]).index)
    for tm in cfg["min_players_from_team"]:  # keep the best options for forced teams
        pool |= set(total[allowed["club"] == tm].nlargest(5).index)
    P = sorted(pool)
    pos = players["pos"].to_dict()
    club = players["club"].to_dict()
    buy = players["price"].to_dict()
    sell = {i: owned.get(i, buy[i]) for i in P}

    m = pulp.LpProblem("fpl_plan", pulp.LpMaximize)
    B = lambda name: pulp.LpVariable(name, cat="Binary")
    s = {(i, g): B(f"s_{i}_{g}") for i in P for g in gws}     # in squad
    x = {(i, g): B(f"x_{i}_{g}") for i in P for g in gws}     # starting XI
    c = {(i, g): B(f"c_{i}_{g}") for i in P for g in gws}     # captain
    t3 = {(i, g): B(f"t_{i}_{g}") for i in P for g in gws}    # triple captain bonus
    bb = {(i, g): B(f"b_{i}_{g}") for i in P for g in gws}    # bench player counted by bench boost
    f = {(i, g): B(f"f_{i}_{g}") for i in P for g in gws}     # free hit squad
    tin = {(i, g): B(f"in_{i}_{g}") for i in P for g in gws}
    tout = {(i, g): B(f"out_{i}_{g}") for i in P for g in gws}
    chip = {(k, g): B(f"chip_{k}_{g}") for k in CHIPS for g in gws}
    ft = {g: pulp.LpVariable(f"ft_{g}", 0, 5, cat="Integer") for g in gws + [gws[-1] + 1]}
    used_ft = {g: pulp.LpVariable(f"u_{g}", 0, 5, cat="Integer") for g in gws}
    hits = {g: pulp.LpVariable(f"h_{g}", 0, 15, cat="Integer") for g in gws}
    bank = {g: pulp.LpVariable(f"bank_{g}", 0) for g in gws}

    m += ft[g0] == ft0
    obj = []
    for n, g in enumerate(gws):
        w = cfg["discount"] ** n
        prev = (lambda i: 1 if i in owned else 0) if g == g0 else (lambda i, g=g: s[i, gws[n - 1]])
        prev_bank = bank0 if g == g0 else bank[gws[n - 1]]
        wc, fh, bbc, tc = (chip[k, g] for k in CHIPS)

        # squad changes and money
        for i in P:
            m += s[i, g] == prev(i) + tin[i, g] - tout[i, g]
        m += bank[g] == prev_bank + pulp.lpSum(tout[i, g] * sell[i] - tin[i, g] * buy[i] for i in P)
        n_in = pulp.lpSum(tin[i, g] for i in P)
        m += n_in <= 15 * (1 - fh)  # free hit leaves the real squad untouched
        m += n_in <= used_ft[g] + hits[g] + 15 * wc + (15 if free_first and g == g0 else 0)
        m += used_ft[g] <= ft[g]
        nxt = gws[n + 1] if n + 1 < len(gws) else gws[-1] + 1
        m += ft[nxt] <= ft[g] - used_ft[g] + 1 - wc - fh  # no weekly +1 in a wildcard / free hit week

        # squad rules (real squad and free hit squad)
        for sq, on in ((s, 1), (f, fh)):
            m += pulp.lpSum(sq[i, g] for i in P) == 15 * on
            for k, cnt in POS_N.items():
                m += pulp.lpSum(sq[i, g] for i in P if pos[i] == k) == cnt * on
            for tm in set(club[i] for i in P):
                m += pulp.lpSum(sq[i, g] for i in P if club[i] == tm) <= 3
            for tm, k in cfg["min_players_from_team"].items():
                m += pulp.lpSum(sq[i, g] for i in P if club[i] == tm) >= k * on
        m += pulp.lpSum(f[i, g] * buy[i] for i in P) <= prev_bank + pulp.lpSum(
            (prev(i) * sell[i]) for i in P) + 200 * (1 - fh)

        # lineup, captain and chips (the free hit squad plays when free hit is on)
        for i in P:
            for v in (x, bb):
                m += v[i, g] <= s[i, g] + fh
                m += v[i, g] <= f[i, g] + 1 - fh
            m += x[i, g] + bb[i, g] <= 1
            m += c[i, g] <= x[i, g]
            m += t3[i, g] <= c[i, g]
        m += pulp.lpSum(x[i, g] for i in P) == 11
        for k, (lo, hi) in XI_RANGE.items():
            m += pulp.lpSum(x[i, g] for i in P if pos[i] == k) >= lo
            m += pulp.lpSum(x[i, g] for i in P if pos[i] == k) <= hi
        m += pulp.lpSum(c[i, g] for i in P) == 1
        m += pulp.lpSum(t3[i, g] for i in P) <= tc
        m += pulp.lpSum(bb[i, g] for i in P) <= 4 * bbc
        m += pulp.lpSum(chip[k, g] for k in CHIPS) <= 1

        # 1.01 keeps the best 11 starting even in a bench boost week; bench_weight is for autosubs
        week = pulp.lpSum((1.01 * x[i, g] + c[i, g] + cfg.get("bench_weight", 0.1) * s[i, g]) * pts(i, g) for i in P)
        # chip_discount False: chip extras undiscounted, so a 5.4 captain now doesn't beat a 7.0 one in week 4
        chip_extra = pulp.lpSum((t3[i, g] + bb[i, g]) * pts(i, g) for i in P)
        cw = w if cfg.get("chip_discount", True) else 1.0
        kw = w if cfg.get("cost_discount", False) else 1.0
        # mini-league: reward a starter's big-score chance when rivals don't own him
        if rivals and haul is not None:
            own = lambda i: rivals["ownership"].get(i, 0.0)
            capt = lambda i: rivals["captaincy"].get(i, 0.0)
            hp = lambda i: float(haul.at[i, f"gw{g}"]) if i in haul.index else 0.0
            r = rivals["risk"] * 10
            # never penalise popular starters, or better players get benched for swing
            week += pulp.lpSum(r * hp(i) * (max(0.0, 1 - 2 * own(i)) * x[i, g] + max(0.0, 1 - 2 * capt(i)) * c[i, g])
                               for i in P)
            # cap the squad, not the XI, so it never benches a better player you own
            diffs = [i for i in P if own(i) <= rivals["owned_by_at_most"] + 1e-9]
            m += pulp.lpSum(s[i, g] for i in diffs) <= max(rivals["max_differentials"],
                                                           sum(1 for i in owned if i in diffs))
            m += pulp.lpSum(f[i, g] for i in diffs) <= rivals["max_differentials"]  # free hit squad too
        # transfer_cost skips moves that gain only a fraction of a point
        # cost_discount True: hits and transfer costs discounted like the points they buy
        obj.append(w * week + cw * chip_extra - kw * (cfg["hit_cost"] * hits[g] + cfg.get("transfer_cost", 0) * used_ft[g]))

    # chip availability and the cost of using one now instead of saving it
    for k in CHIPS:
        for g in gws:
            if not any(a <= g <= b for a, b in windows.get(k, [])):
                m += chip[k, g] == 0
        for a, b in windows.get(k, []):
            in_win = [g for g in gws if a <= g <= b]
            if b > gws[-1]:  # the window outlasts the plan, so saving the chip still has value
                m += pulp.lpSum(chip[k, g] for g in in_win) <= 1
                obj.append(-cfg["chip_reserve_points"][k] * pulp.lpSum(chip[k, g] for g in in_win))
            elif [g for g in in_win if not (active and g == g0 and k not in active)]:
                # it expires inside the plan: an unused chip is worth nothing, so play it in its best week
                # (the rivals bonus once made a free hit look worse than keeping 6 differentials, so it vanished)
                m += pulp.lpSum(chip[k, g] for g in in_win) == 1
            else:
                m += pulp.lpSum(chip[k, g] for g in in_win) <= 1
        if active:
            m += chip[k, g0] == (1 if k in active else 0)
    for i in cfg.get("sell", []):  # players you want gone this week
        if i in owned:
            m += s[i, g0] == 0
    for i in cfg.get("keep", []):  # players you want to hold no matter what
        if i in owned:
            for g in gws:
                m += s[i, g] == 1
    if active & {"wildcard", "freehit"}:  # chip already played and squad built for this week
        for i in P:
            m += tin[i, g0] == 0
    end_w = cfg["discount"] ** len(gws) if cfg.get("cost_discount", False) else 1.0
    obj.append(end_w * cfg["value_of_saved_free_transfer"] * ft[gws[-1] + 1])
    m += pulp.lpSum(obj)
    m.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit or cfg["solver_seconds"]))

    # pulp says "Optimal" even when CBC hit the time limit; sol_status tells them apart
    proven = m.status == pulp.LpStatusOptimal and m.sol_status == pulp.LpSolutionOptimal
    plan = Plan("Optimal" if proven else pulp.LpStatus[m.status] if m.status != 1 else "Time limit (best found, not proven)")
    v = lambda var: (var.value() or 0) > 0.5
    for g in gws:
        chips_on = [k for k in CHIPS if v(chip[k, g])]
        fh_on = "freehit" in chips_on
        squad = [i for i in P if v(s[i, g])]
        playing = [i for i in P if v(f[i, g] if fh_on else s[i, g])]
        xi = [i for i in playing if v(x[i, g])]
        bench = sorted((i for i in playing if not v(x[i, g])), key=lambda i: (pos[i] == 1, -pts(i, g)))
        cap = next(i for i in xi if v(c[i, g]))
        vice = max((i for i in xi if i != cap), key=lambda i: pts(i, g))
        n_hits = round(hits[g].value())
        points = sum(pts(i, g) for i in xi) + pts(cap, g) * (2 if "3xc" in chips_on else 1)
        if "bboost" in chips_on:
            points += sum(pts(i, g) for i in bench)
        points -= cfg["hit_cost"] * n_hits
        plan.weeks.append(Week(g, chips_on[0] if chips_on else None, squad, playing, xi, bench, cap, vice,
                               [i for i in P if v(tin[i, g])], [i for i in P if v(tout[i, g])], n_hits,
                               round(ft[g].value()), bank[g].value(), points))
    return plan


def check_week(week, players, cfg):
    pos, club = players["pos"], players["club"]
    pl, xi = week.playing, week.xi
    problems = []
    if len(pl) != 15 or len(xi) != 11:
        problems.append(f"{len(pl)} in squad, {len(xi)} starting")
    for k, n in POS_N.items():
        if sum(pos[i] == k for i in pl) != n:
            problems.append(f"wrong number in position {k}")
        lo, hi = XI_RANGE[k]
        if not lo <= sum(pos[i] == k for i in xi) <= hi:
            problems.append(f"invalid formation (position {k})")
    counts = pd.Series([club[i] for i in pl]).value_counts()
    problems += [f"more than 3 from {tm}" for tm, n in counts.items() if n > 3]
    if any(club[i] in cfg["banned_teams"] for i in pl):
        problems.append("banned team in squad")
    problems += [f"fewer than {k} from {tm}" for tm, k in cfg["min_players_from_team"].items() if counts.get(tm, 0) < k]
    if week.bank < -1e-6:
        problems.append(f"overspent (bank {week.bank:.1f})")
    if week.captain not in xi:
        problems.append("captain not starting")
    return problems
