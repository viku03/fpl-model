"""Solver tests on a small made-up league."""
import pandas as pd

from fpl.solver import check_week, solve

CFG = {"banned_teams": ["LIV"], "min_players_from_team": {"MUN": 1}, "discount": 1.0, "hit_cost": 4,
       "value_of_saved_free_transfer": 0.0, "chip_reserve_points": {"wildcard": 99, "freehit": 99, "bboost": 99, "3xc": 99},
       "players_per_position": 30, "solver_seconds": 30, "transfer_cost": 0.0}
CLUBS = ["ARS", "CHE", "MUN", "LIV", "TOT", "NEW", "AVL", "BHA"]


def league():
    rows, pid = [], 0
    for pos, n in ((1, 6), (2, 14), (3, 14), (4, 8)):
        for _ in range(n):
            pid += 1
            rows.append(dict(id=pid, pos=pos, club=CLUBS[pid % len(CLUBS)], price=5.0))
    players = pd.DataFrame(rows).set_index("id")
    pred = pd.DataFrame({"gw1": 3.0, "gw2": 3.0}, index=players.index)
    return players, pred


def squad(players):
    out = []
    for pos, n in ((1, 2), (2, 5), (3, 5), (4, 3)):
        cand = players[(players.pos == pos) & (players.club != "LIV")]
        picked = []
        for i, r in cand.iterrows():
            if sum(players.club[j] == r.club for j in out + picked) < 3:
                picked.append(i)
            if len(picked) == n:
                break
        out += picked
    assert any(players.club[i] == "MUN" for i in out)
    return out


def test_plan_follows_rules():
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    plan = solve(pred, players, owned, 0.0, 1, {}, CFG)
    assert plan.status == "Optimal"
    for w in plan.weeks:
        assert check_week(w, players, CFG) == []


def tiny_upgrade_setup(gain):
    players, pred = league()
    mine = squad(players)
    owned = {i: 5.0 for i in mine}
    out_id = next(i for i in mine if players.pos[i] == 3 and players.club[i] != "MUN")
    in_id = next(i for i in players.index if players.pos[i] == 3 and i not in owned
                 and players.club[i] == players.club[out_id])
    pred.loc[in_id] = 3.0 + gain / 2  # spread over the 2 weeks
    return players, pred, owned, in_id


def test_transfer_cost_skips_tiny_gains():
    players, pred, owned, in_id = tiny_upgrade_setup(0.3)
    plan = solve(pred, players, owned, 0.0, 1, {}, dict(CFG, transfer_cost=1.0))
    assert plan.weeks[0].ins == []


def test_clear_upgrade_is_taken():
    players, pred, owned, in_id = tiny_upgrade_setup(3.0)
    plan = solve(pred, players, owned, 0.0, 1, {}, dict(CFG, transfer_cost=1.0))
    assert plan.weeks[0].ins == [in_id]


def test_never_picks_banned_club():
    players, pred = league()
    pred.loc[players.club == "LIV"] = 20.0  # even if Liverpool players look amazing
    plan = solve(pred, players, {}, 100.0, 1, {}, CFG, free_first=True)
    assert not any(players.club[i] == "LIV" for i in plan.weeks[0].squad)


# --- mini-league differentials --------------------------------------------------------------

from fpl.rivals import risk_settings  # noqa: E402


def test_risk_grows_when_far_behind_with_few_weeks_left():
    now = risk_settings(gap=100, weeks_left=27)
    late = risk_settings(gap=100, weeks_left=8)
    close = risk_settings(gap=20, weeks_left=27)
    assert late["risk"] > now["risk"] > close["risk"] > 0


def test_leading_turns_protective():
    s = risk_settings(gap=-15, weeks_left=10)
    assert s["risk"] < 0


def test_chasing_stays_a_tie_breaker():
    """Bug: 139 behind gave risk 1.0, which captained a 5.3 over a 6.2 and lowered the chance of catching up."""
    s = risk_settings(gap=139, weeks_left=23)
    assert s["risk"] <= 0.25 and s["max_differentials"] >= 6
    players, pred, owned, haul, rivals = diff_setup(cap=6, risk=s["risk"])
    best, other = [i for i in owned if players.pos[i] == 3][:2]
    pred.loc[best], pred.loc[other] = 6.2, 5.3
    haul.loc[best], haul.loc[other] = 0.23, 0.18
    rivals = dict(rivals, captaincy={best: 1.0}, ownership={**rivals["ownership"], other: 0.7})
    assert solve(pred, players, owned, 0.0, 1, {}, CFG, haul=haul, rivals=rivals).weeks[0].captain == best

def diff_setup(cap, risk=1.0):
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    haul = pred * 0 + 0.05
    # every player nobody else owns except the current squad, which rivals all own
    ownership = {i: 1.0 for i in owned}
    rivals = dict(ownership=ownership, captaincy={}, risk=risk, max_differentials=cap, owned_by_at_most=1 / 7)
    return players, pred, owned, haul, rivals


def test_differential_cap_respected():
    players, pred, owned, haul, rivals = diff_setup(cap=2)
    pred[:] = 3.0
    for i in players.index:
        if i not in owned:
            pred.loc[i] = 3.5  # differentials slightly better everywhere
    plan = solve(pred, players, owned, 0.0, 5, {}, CFG, free_first=True, haul=haul, rivals=rivals)
    for w in plan.weeks:
        assert sum(rivals["ownership"].get(i, 0) <= 1 / 7 for i in w.xi) <= 2


def test_equal_points_prefers_the_differential():
    players, pred, owned, haul, rivals = diff_setup(cap=4)
    out_id = next(i for i in owned if players.pos[i] == 3 and players.club[i] != "MUN")
    in_id = next(i for i in players.index if players.pos[i] == 3 and i not in owned
                 and players.club[i] == players.club[out_id])
    haul.loc[[out_id, in_id]] = 0.3
    plan = solve(pred, players, owned, 0.0, 1, {}, CFG, haul=haul, rivals=rivals)
    assert in_id in plan.weeks[0].squad  # same expected points, but rivals don't have him


def test_chip_never_left_to_expire():
    """A chip whose window ends inside the plan must be used (it's worth nothing afterwards)."""
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    plan = solve(pred, players, owned, 0.0, 1, {"3xc": [(1, 2)]}, CFG)
    assert any(w.chip == "3xc" for w in plan.weeks)


def test_sell_list_forces_player_out():
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    target = next(i for i in owned if players.pos[i] == 1)
    plan = solve(pred, players, owned, 0.0, 1, {}, dict(CFG, sell=[target]))
    assert target not in plan.weeks[0].squad and target in plan.weeks[0].outs


def test_time_limit_is_not_reported_as_optimal(monkeypatch):
    """Bug: pulp says "Optimal" when CBC stops at the time limit with an unproven answer."""
    import pulp
    real = pulp.LpProblem.solve

    def stopped_early(self, solver=None, **kw):
        out = real(self, solver, **kw)
        self.sol_status = pulp.LpSolutionIntegerFeasible
        return out
    monkeypatch.setattr(pulp.LpProblem, "solve", stopped_early)
    players, pred = league()
    plan = solve(pred, players, {i: 5.0 for i in squad(players)}, 0.0, 1, {}, CFG)
    assert plan.status != "Optimal" and "time limit" in plan.status.lower()


def test_small_problem_is_proven_optimal():
    players, pred = league()
    plan = solve(pred, players, {i: 5.0 for i in squad(players)}, 0.0, 1, {}, CFG)
    assert plan.status == "Optimal"


def test_triple_captain_waits_for_the_better_week():
    """Bug: discounting made a 5.4 captain in week 1 beat a 7.0 captain in week 4."""
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    star = next(i for i in owned if players.pos[i] == 3)
    pred = pd.DataFrame(3.0, index=players.index, columns=[f"gw{g}" for g in range(1, 5)])
    pred.loc[star] = [5.4, 3.0, 3.0, 7.0]
    cfg = dict(CFG, discount=0.9, chip_discount=False, chip_reserve_points=dict(CFG["chip_reserve_points"], **{"3xc": 0}))
    plan = solve(pred, players, owned, 0.0, 1, {"3xc": [(1, 10)]}, cfg)
    assert [w.chip for w in plan.weeks] == [None, None, None, "3xc"]


def test_free_hit_used_before_it_expires_even_with_rivals_bonus():
    """Bug: the rivals bonus made a free hit look worse than keeping 6 differentials, so it expired unused."""
    players, pred, owned, haul, rivals = diff_setup(cap=2)
    ownership = {i: 0.0 for i in owned}  # rivals own none of my squad: every owned player is a differential
    for i in players.index:
        if i not in owned:
            ownership[i] = 1.0
    rivals = dict(rivals, ownership=ownership)
    haul = haul * 0 + 0.3
    plan = solve(pred, players, owned, 0.0, 1, {"freehit": [(1, 2)]}, CFG, haul=haul, rivals=rivals)
    assert any(w.chip == "freehit" for w in plan.weeks)


def test_end_value_sees_past_the_horizon():
    # +0.4 over the plan (0.8 as captain) doesn't beat transfer_cost 1.0; kept 3 more weeks (+0.44) it does
    players, pred, owned, in_id = tiny_upgrade_setup(0.4)
    cfg = dict(CFG, transfer_cost=1.0)
    assert in_id not in solve(pred, players, owned, 0.0, 1, {}, cfg).weeks[0].ins
    assert in_id in solve(pred, players, owned, 0.0, 1, {}, dict(cfg, end_value_weeks=3)).weeks[0].ins


# --- bench places ---------------------------------------------------------------------------

SLOTS = [0.4, 0.1, 0.01, 0.01]
FREE_HIT = {"freehit": [(1, 10)]}


def free_hit(players, pred, owned, cfg, **kw):
    return solve(pred[["gw1"]], players, owned, 0.0, 1, FREE_HIT, cfg, active={"freehit"}, **kw).weeks[0]


def test_free_hit_bench_is_not_random():
    """Bug: the bench weight sat on the real squad, so a free hit bench was worth nothing and came out random."""
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    # 4 strong midfielders/defenders too many to start: the spare ones should be first on the bench
    strong = [i for i in players.index if players.pos[i] in (2, 3) and players.club[i] != "LIV"][::2][:12]
    pred.loc[strong] = 5.0
    w = free_hit(players, pred, owned, dict(CFG, free_hit_bench_slots=SLOTS))
    assert check_week(w, players, CFG) == []
    assert pred.gw1[w.bench[0]] == 5.0


def test_bench_slots_do_not_weaken_the_xi_for_a_late_sub():
    # 1.0 more for the XI beats 3.0 more for a third sub who comes on 1% of the time
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    star = next(i for i in players.index if players.pos[i] == 3 and i not in owned and players.club[i] != "LIV")
    pred.loc[star], players.loc[star, "price"] = 4.0, 8.0
    cheap = [i for i in players.index if i not in owned and i != star and players.club[i] != "LIV"]
    players.loc[cheap, "price"], pred.loc[cheap] = 4.0, 0.5
    w = free_hit(players, pred, owned, dict(CFG, free_hit_bench_slots=SLOTS))
    assert star in w.xi
    assert any(i in w.bench for i in cheap)


def test_free_hit_differential_cap_counts_only_the_xi():
    """Bug: the cap counted the bench, so a free hit benched popular players worse than the differentials left out."""
    players, pred, owned, haul, rivals = diff_setup(cap=2)
    pred.loc[[i for i in players.index if i not in owned]] = 3.4  # nobody else owns these: better on the bench
    diff = lambda ids: sum(i not in owned for i in ids)
    w = free_hit(players, pred, owned, dict(CFG, free_hit_bench_slots=SLOTS), haul=haul * 0, rivals=rivals)
    assert diff(w.xi) <= 2 and diff(w.bench) >= 1
    old = free_hit(players, pred, owned, dict(CFG, free_hit_bench_slots=SLOTS, free_hit_cap_counts_bench=True),
                   haul=haul * 0, rivals=rivals)
    assert diff(old.playing) <= 2


def test_bench_slots_leave_normal_weeks_alone():
    """On the real squad these weights lost about 150 points in a 2024-25 replay."""
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    plain = solve(pred, players, owned, 0.0, 1, {}, CFG)
    slots = solve(pred, players, owned, 0.0, 1, {}, dict(CFG, free_hit_bench_slots=SLOTS))
    assert abs(plain.value - slots.value) < 1e-6


def test_free_hit_cap_bends_when_no_squad_can_meet_it():
    """Bug: too few players owned by rivals made the free hit infeasible, and an expiring chip then crashed the plan."""
    players, pred, owned, haul, rivals = diff_setup(cap=1)
    rivals = dict(rivals, ownership={})  # everyone is a differential
    w = free_hit(players, pred, owned, dict(CFG, free_hit_bench_slots=SLOTS), haul=haul, rivals=rivals)
    assert check_week(w, players, CFG) == []


def test_impossible_plan_raises_a_clear_error():
    """Bug: an infeasible plan raised StopIteration, which ended a backtest loop after 7 of 74 weeks."""
    import pytest
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    with pytest.raises(RuntimeError, match="No plan fits"):
        solve(pred, players, owned, 0.0, 1, {}, dict(CFG, min_players_from_team={"MUN": 4}))


def test_runner_up_does_something_else_this_week():
    players, pred, owned, in_id = tiny_upgrade_setup(3.0)
    best = solve(pred, players, owned, 0.0, 1, {}, CFG)
    second = solve(pred, players, owned, 0.0, 1, {}, CFG, avoid=(None, set(best.weeks[0].ins)))
    assert set(second.weeks[0].ins) != set(best.weeks[0].ins)
    assert second.value <= best.value + 1e-6


def test_runner_up_to_a_free_hit_does_not_play_it_this_week():
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    best = solve(pred, players, owned, 0.0, 1, {"freehit": [(1, 2)]}, CFG)
    chip = best.weeks[0].chip
    second = solve(pred, players, owned, 0.0, 1, {"freehit": [(1, 2)]}, CFG, avoid=(chip, set(best.weeks[0].ins)))
    assert (second.weeks[0].chip, set(second.weeks[0].ins)) != (chip, set(best.weeks[0].ins))


def test_no_plan_in_time_is_retried_with_more(monkeypatch):
    """Bug: CBC hit the time limit before finding any legal plan and the season replay stopped."""
    import pulp
    real, calls = pulp.LpProblem.solve, []

    def slow_start(self, solver=None, **kw):
        calls.append(solver.timeLimit)
        if len(calls) == 1:
            self.status, self.sol_status = pulp.LpStatusNotSolved, pulp.LpSolutionNoSolutionFound
            return self.status
        return real(self, solver, **kw)
    monkeypatch.setattr(pulp.LpProblem, "solve", slow_start)
    players, pred = league()
    plan = solve(pred, players, {i: 5.0 for i in squad(players)}, 0.0, 1, {}, CFG)
    assert plan.weeks and calls == [30, 90]


def test_wildcard_never_buys_and_sells_the_same_player():
    """Bug: with free moves a player could be listed as bought and sold in the same week, which crashed a replay."""
    import pulp
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    seen = {}
    real = pulp.LpProblem.solve

    def wants_both(self, solver=None, **kw):
        new = next(i for i in players.index if i not in owned and players.club[i] != "LIV")
        v = self.variablesDict()
        self.setObjective(self.objective + 1000 * (v[f"in_{new}_1"] + v[f"out_{new}_1"]))
        seen["id"] = new
        return real(self, solver, **kw)
    pulp.LpProblem.solve = wants_both
    try:
        w = solve(pred, players, owned, 0.0, 1, {"wildcard": [(1, 2)]}, CFG).weeks[0]
    finally:
        pulp.LpProblem.solve = real
    assert seen["id"] in w.ins and not set(w.ins) & set(w.outs)


def test_hit_bar_needs_more_than_the_four_points_back():
    """Replays of 2024-25 and 2025-26: hits cost 3.7 pts a week and only earned about 1 back."""
    # waiting for next week's free move loses 5 (captain): over 4, under 8
    players, pred, owned, in_id = tiny_upgrade_setup(5.0)
    assert in_id in solve(pred, players, owned, 0.0, 0, {}, CFG).weeks[0].ins
    assert solve(pred, players, owned, 0.0, 0, {}, dict(CFG, hit_bar=8)).weeks[0].ins == []
    pred.loc[in_id] = 9.0
    w = solve(pred, players, owned, 0.0, 0, {}, dict(CFG, hit_bar=8)).weeks[0]
    assert w.hits == 1 and abs(w.points - (10 * 3.0 + 2 * 9.0 - 4)) < 1e-6  # the report still shows the real -4


def test_free_hit_charges_the_selling_price_for_players_you_keep():
    """Bug: kept players cost today's price, so 15 players up £0.2m each made keeping your own squad "too expensive"."""
    players, pred = league()
    mine = squad(players)
    players["price"] = [5.2 if i in mine else 5.0 for i in players.index]
    pred.loc[mine] = 9.0
    owned = {i: 5.0 for i in mine}
    for first in ({"freehit"}, set()):  # played this week, or planned for week 2
        window = {"freehit": [(1, 2)] if first else [(2, 2)]}
        plan = solve(pred, players, owned, 0.0, 1, window, CFG, active=first)
        w = next(w for w in plan.weeks if w.chip == "freehit")
        assert set(w.xi) <= set(mine)
    # a new player still costs today's price: with every price at 5.2, none can be bought with £5.0m
    players["price"] = 5.2
    pred.loc[:] = 9.0
    pred.loc[mine] = 1.0
    w = solve(pred, players, owned, 0.0, 1, {"freehit": [(1, 2)]}, CFG, active={"freehit"}).weeks[0]
    assert set(w.playing) == set(mine)


def test_player_who_joins_a_banned_club_is_sold():
    """Bug: the planner kept him, then failed its own rules check, so there was no report at all."""
    players, pred = league()
    mine = squad(players)
    gone = next(i for i in mine if players.club[i] != "MUN")
    players.loc[gone, "club"] = "LIV"
    pred.loc[gone] = 20.0
    owned = {i: 5.0 for i in mine}
    plan = solve(pred, players, owned, 0.0, 1, {}, dict(CFG, keep=[gone]))
    assert plan.weeks[0].outs == [gone]
    assert all(check_week(w, players, CFG) == [] for w in plan.weeks)
    # with this week's free hit already played he can't be sold until next week, but he doesn't play
    plan = solve(pred, players, owned, 0.0, 1, {"freehit": [(1, 2)]}, CFG, active={"freehit"})
    assert all(check_week(w, players, CFG) == [] for w in plan.weeks) and gone in plan.weeks[1].outs


def test_more_chips_than_weeks_left():
    """Bug: with 2 weeks left and 3 or 4 chips, every chip had to be played, so no plan was possible."""
    from fpl.solver import CHIPS, most_chips
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    plan = solve(pred, players, owned, 0.0, 1, {k: [(1, 2)] for k in CHIPS}, CFG)
    assert all(w.chip for w in plan.weeks) and len({w.chip for w in plan.weeks}) == 2
    plan = solve(pred, players, owned, 0.0, 1, {k: [(1, 2)] for k in CHIPS}, CFG, active={"3xc"})
    assert plan.weeks[0].chip == "3xc" and plan.weeks[1].chip not in (None, "3xc")
    assert most_chips([[1, 2], [1, 2], [1, 2]]) == 2 and most_chips([[1], [1, 2]]) == 2
    assert most_chips([[], [1]]) == 1 and most_chips([]) == 0
