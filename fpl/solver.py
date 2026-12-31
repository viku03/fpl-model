"""The optimisation behind planner.py: transfers, hits, XI, captain and chips over several weeks."""
from dataclasses import dataclass, field

import pandas as pd
import pulp

POS_N = {1: 2, 2: 5, 3: 5, 4: 3}
KEEPER_SLOT = 3  # free_hit_bench_slots order: first, second, third outfield sub, then the keeper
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
    value: float = 0.0   # what the planner maximised: points plus bench, saved transfers, chips kept, end value


def likely_range(week, pts):
    """Low and high score for a week: about 2 weeks in 3 land between them.

    A player's variance grows with his prediction: 3.65 x pred - 1.8, fitted on 14,881 player-weeks of the 2024-25
    and 2025-26 replays. It held for whole teams: 67% of 1,519 made-up XIs landed inside (61% of 76 unlimited-budget XIs).
    """
    times = dict.fromkeys(week.xi, 1)
    times[week.captain] = 3 if week.chip == "3xc" else 2
    if week.chip == "bboost":
        times |= dict.fromkeys(week.bench, 1)
    spread = sum(n * n * max(3.65 * pts(i) - 1.8, 0) for i, n in times.items()) ** 0.5
    return week.points - spread, week.points + spread


def chip_windows(chip_rules, chips_used, g0):
    windows = {}
    for c in chip_rules:
        used = any(u["name"] == c["name"] and c["start_event"] <= u["gw"] <= c["stop_event"] and u["gw"] < g0
                   for u in chips_used)
        if not used:
            windows.setdefault(c["name"], []).append((c["start_event"], c["stop_event"]))
    return windows


def most_chips(weeks_by_chip):
    """How many chips can be played when each week takes only one. weeks_by_chip: the weeks each chip could go in."""
    if not weeks_by_chip:
        return 0
    first, rest = weeks_by_chip[0], weeks_by_chip[1:]
    used = [1 + most_chips([[g for g in weeks if g != week] for weeks in rest]) for week in first]
    return max([most_chips(rest), *used])


def solve(pred, players, owned, bank0, ft0, windows, cfg, active=(), time_limit=None, free_first=False,
          haul=None, rivals=None, avoid=None):
    """pred: DataFrame (index player id, columns gw<N>) of predicted points.
    players: DataFrame (index player id) with pos (1-4), club, price.
    owned: {player id: selling price} for your 15. active: chips already played this week.
    free_first: unlimited free transfers in the first week (building a squad from scratch).
    avoid: (chip, ids brought in) for the first week that the plan must not repeat, to find the runner-up.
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
    slots = cfg.get("free_hit_bench_slots")  # how often each bench place comes on; None = bench ignored
    # no need for binaries: once the squad and XI are fixed, filling the places in order is already the best answer
    sub = {(i, g, k): pulp.LpVariable(f"sub{k}_{i}_{g}", 0, 1) for i in P for g in gws for k in range(4)
           if slots and (k == KEEPER_SLOT) == (pos[i] == 1)}
    real_slots = cfg.get("bench_slots")  # same idea for normal weeks, replacing bench_weight (experiments only)
    rsub = {(i, g, k): pulp.LpVariable(f"rsub{k}_{i}_{g}", 0, 1) for i in P for g in gws for k in range(4)
            if real_slots and (k == KEEPER_SLOT) == (pos[i] == 1)}
    tin = {(i, g): B(f"in_{i}_{g}") for i in P for g in gws}
    tout = {(i, g): B(f"out_{i}_{g}") for i in P for g in gws}
    chip = {(k, g): B(f"chip_{k}_{g}") for k in CHIPS for g in gws}
    ft = {g: pulp.LpVariable(f"ft_{g}", 0, 5, cat="Integer") for g in gws + [gws[-1] + 1]}
    used_ft = {g: pulp.LpVariable(f"u_{g}", 0, 5, cat="Integer") for g in gws}
    hits = {g: pulp.LpVariable(f"h_{g}", 0, 15, cat="Integer") for g in gws}
    bank = {g: pulp.LpVariable(f"bank_{g}", 0) for g in gws}

    m += ft[g0] == ft0
    obj = []
    banned = {i for i in owned if club[i] in cfg["banned_teams"]}  # he moved there while you owned him
    risen = [i for i in owned if buy[i] > sell[i]]
    for n, g in enumerate(gws):
        w = cfg["discount"] ** n
        prev = (lambda i: 1 if i in owned else 0) if g == g0 else (lambda i, g=g: s[i, gws[n - 1]])
        prev_bank = bank0 if g == g0 else bank[gws[n - 1]]
        wc, fh, bbc, tc = (chip[k, g] for k in CHIPS)

        # squad changes and money
        for i in P:
            m += s[i, g] == prev(i) + tin[i, g] - tout[i, g]
            m += tin[i, g] + tout[i, g] <= 1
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
        # a player you own and keep in the free hit squad costs what you'd sell him for, not today's price
        kept = {i: pulp.LpVariable(f"kept_{i}_{g}", 0, 1) for i in risen}
        for i in risen:
            m += kept[i] <= f[i, g]
            m += kept[i] <= prev(i)
        m += pulp.lpSum(f[i, g] * buy[i] for i in P) - pulp.lpSum(
            kept[i] * (buy[i] - sell[i]) for i in risen) <= prev_bank + pulp.lpSum(
            (prev(i) * sell[i]) for i in P) + 200 * (1 - fh)
        for i in banned:
            m += f[i, g] == 0
            if g != g0 or not active & {"wildcard", "freehit"}:  # those weeks allow no more transfers
                m += s[i, g] == 0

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
        flat = 0 if real_slots else cfg.get("bench_weight", 0.1)
        week = pulp.lpSum((1.01 * x[i, g] + c[i, g] + flat * s[i, g]) * pts(i, g) for i in P)
        if real_slots:
            for i in P:
                m += x[i, g] + pulp.lpSum(rsub[i, g, k] for k in range(4) if (i, g, k) in rsub) <= s[i, g] + fh
            for k in range(4):
                m += pulp.lpSum(rsub[i, g, k] for i in P if (i, g, k) in rsub) <= 1 - fh - bbc
            week += pulp.lpSum(real_slots[k] * pts(i, g) * rsub[i, g, k] for i, g_, k in rsub if g_ == g)
        if slots:
            # bench_weight sits on the real squad, so a free hit bench was worth nothing and came out random.
            # Only for free hits: on the real squad these weights lost ~150 pts in a 2024-25 replay (2025-26 level)
            for i in P:
                seat = pulp.lpSum(sub[i, g, k] for k in range(4) if (i, g, k) in sub)
                m += x[i, g] + seat <= f[i, g] + 1 - fh
            for k in range(4):
                m += pulp.lpSum(sub[i, g, k] for i in P if (i, g, k) in sub) <= fh
            week += pulp.lpSum(slots[k] * pts(i, g) * sub[i, g, k] for i in P for k in range(4) if (i, g, k) in sub)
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
            if cfg.get("free_hit_cap_counts_bench", False):
                m += pulp.lpSum(f[i, g] for i in diffs) <= rivals["max_differentials"]
            else:  # a free hit squad is bought from scratch, so only its XI counts: bench places were going to
                # popular players worse than the differentials they replaced (Jackson 3.0 over a 4.3)
                # (over is a last resort: some weeks no legal squad has so few differentials, e.g. a cap of 1)
                over = pulp.LpVariable(f"over_{g}", 0)
                m += pulp.lpSum(x[i, g] for i in diffs) <= rivals["max_differentials"] + 11 * (1 - fh) + over
                obj.append(-20 * over)
        # transfer_cost skips moves that gain only a fraction of a point
        # cost_discount True: hits and transfer costs discounted like the points they buy
        # hit_bar above 4: predictions shift every week, so most hits chased gaps that were not real
        hit = cfg.get("hit_bar", cfg["hit_cost"])
        obj.append(w * week + cw * chip_extra - kw * (hit * hits[g] + cfg.get("transfer_cost", 0) * used_ft[g]))

    # chip availability and the cost of using one now instead of saving it
    expiring, expiring_weeks = [], []
    for k in CHIPS:
        for g in gws:
            if not any(a <= g <= b for a, b in windows.get(k, [])):
                m += chip[k, g] == 0
        for a, b in windows.get(k, []):
            in_win = [g for g in gws if a <= g <= b]
            if b > gws[-1]:  # the window outlasts the plan, so saving the chip still has value
                m += pulp.lpSum(chip[k, g] for g in in_win) <= 1
                obj.append(-cfg["chip_reserve_points"][k] * pulp.lpSum(chip[k, g] for g in in_win))
            else:
                m += pulp.lpSum(chip[k, g] for g in in_win) <= 1
                expiring.append(pulp.lpSum(chip[k, g] for g in in_win))
                if k in active and g0 in in_win:
                    expiring_weeks.append([g0])
                else:
                    expiring_weeks.append([g for g in in_win if not (active and g == g0)])
        if active:
            m += chip[k, g0] == (1 if k in active else 0)
    # these expire inside the plan: an unused chip is worth nothing, so play them in their best weeks, or as many as
    # fit when there are more chips than weeks
    # (the rivals bonus once made a free hit look worse than keeping 6 differentials, so it vanished)
    if expiring:
        m += pulp.lpSum(expiring) == most_chips(expiring_weeks)
    for i in cfg.get("sell", []):  # players you want gone this week
        if i in owned:
            m += s[i, g0] == 0
    for i in cfg.get("keep", []):  # players you want to hold no matter what
        if i in owned and i not in banned:
            for g in gws:
                m += s[i, g] == 1
    if active & {"wildcard", "freehit"}:  # chip already played and squad built for this week
        for i in P:
            m += tin[i, g0] == 0
    if avoid:
        chip0, ins0 = avoid
        changed = pulp.lpSum(1 - tin[i, g0] if i in ins0 else tin[i, g0] for i in P)
        changed += 1 - chip[chip0, g0] if chip0 else pulp.lpSum(chip[k, g0] for k in CHIPS)
        m += changed >= 1
    end_w = cfg["discount"] ** len(gws) if cfg.get("cost_discount", False) else 1.0
    obj.append(end_w * cfg["value_of_saved_free_transfer"] * ft[gws[-1] + 1])
    # the plan ends at its last week but the season doesn't: value the final squad for end_value_weeks more weeks
    # at each player's average over the plan (11/15 of a squad plays), so a move that only pays off in week 7+
    # isn't invisible and one that's only good for the last week isn't overvalued
    k = cfg.get("end_value_weeks", 0)
    if k:
        avg = pred.reindex(P).fillna(0).mean(axis=1).to_dict()
        tail = cfg["discount"] ** len(gws) * sum(cfg["discount"] ** j for j in range(k))
        if cfg.get("end_value_xi"):  # value the best legal 11 of the final squad, plus bench_weight for the rest
            e = {i: pulp.LpVariable(f"end_{i}", 0, 1) for i in P}
            for i in P:
                m += e[i] <= s[i, gws[-1]]
            m += pulp.lpSum(e.values()) == 11
            for q, (lo, hi) in XI_RANGE.items():
                m += pulp.lpSum(e[i] for i in P if pos[i] == q) >= lo
                m += pulp.lpSum(e[i] for i in P if pos[i] == q) <= hi
            bw = cfg.get("bench_weight", 0.1)
            obj.append(tail * pulp.lpSum(avg[i] * ((1 - bw) * e[i] + bw * s[i, gws[-1]]) for i in P))
        else:
            obj.append(tail * 11 / 15 * pulp.lpSum(avg[i] * s[i, gws[-1]] for i in P))
    m += pulp.lpSum(obj)
    # gapRel: stop once provably within this fraction of the best plan, so the result doesn't depend on how busy
    # the machine was when the time limit hit (that made backtest runs differ by 100-200 pts)
    limit = time_limit or cfg["solver_seconds"]
    for extra in (1, 3, 9):  # on a busy machine the limit can pass before any legal plan is found: allow more time
        m.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=limit * extra, gapRel=cfg.get("solver_gap"),
                                  threads=cfg.get("solver_threads")))
        if m.status != pulp.LpStatusNotSolved:
            break

    # pulp says "Optimal" even when CBC hit the time limit; sol_status tells them apart
    proven = m.status == pulp.LpStatusOptimal and m.sol_status == pulp.LpSolutionOptimal
    plan = Plan("Optimal" if proven else pulp.LpStatus[m.status] if m.status != 1 else "Time limit (best found, not proven)")
    if m.sol_status not in (pulp.LpSolutionOptimal, pulp.LpSolutionIntegerFeasible):
        # used to surface as a bare StopIteration, which silently ended a backtest loop early
        raise RuntimeError(f"No plan fits the rules ({pulp.LpStatus[m.status]})")
    plan.value = pulp.value(m.objective)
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
