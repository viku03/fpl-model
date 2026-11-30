"""One test per bug found so far, so none of them can come back.
Each test names the bug it guards against."""
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from fpl import model as M  # noqa: E402
from fpl import team_news  # noqa: E402
from fpl.solver import solve  # noqa: E402
from fpl.state import purchase_from_history, real_squad_gw  # noqa: E402
from tests.test_solver import CFG, league, squad  # noqa: E402



@pytest.fixture(scope="module")
def FIX():
    return {f["id"]: f for f in json.load(open("data/fix.json"))}


@pytest.fixture(scope="module")
def current():
    return M.load_current()


# --- data loading ---------------------------------------------------------------------------

@pytest.mark.needs_data
def test_live_matches_not_used_as_finished(current, FIX):
    """Bug: mid-gameweek, live/unplayed matches had 0 minutes and halved every prediction."""
    real = current[current["future"] != True]  # noqa: E712
    assert all(FIX[f]["finished"] or FIX[f]["finished_provisional"] for f in real["fixture"].unique())


@pytest.mark.needs_data
def test_summer_signings_credited_to_club_they_played_for(current, FIX):
    """Bug: a player's early-season games were counted for his new club after a transfer."""
    real = current[current["future"] != True].sample(500, random_state=0)  # noqa: E712
    for r in real.itertuples():
        f = FIX[r.fixture]
        assert r.team == M.team_name[f["team_h"] if r.was_home else f["team_a"]]


@pytest.mark.needs_data
def test_assistant_manager_rows_dropped():
    """Bug: 2024-25 'AM' (assistant manager chip) rows were trained on as midfielders."""
    d = M.load_past("2024-25")
    assert set(d["pos"].unique()) <= {1, 2, 3, 4}
    assert "AM" not in set(d["position"])


@pytest.mark.needs_data
def test_missing_xg_is_unknown_not_zero():
    """Bug: 2022-23 stored xG as 0 before GW16, which reads as 'no chances'."""
    d = M.load_past("2022-23")
    assert d[d.GW < 16]["expected_goals"].isna().all()
    assert d[d.GW >= 16]["expected_goals"].notna().any()


@pytest.mark.needs_data
def test_prior_season_per_90_not_per_start():
    """Bug: last season's numbers were divided by starts, so a sub with 1 start looked elite.
    Also: 2021-22 has no starts / xGI columns and crashed."""
    p = M.load_prior("2023-24")  # uses 2022-23 totals
    assert (p["prior_total_points"].dropna() < 20).all()
    p21 = M.load_prior("2022-23")  # uses 2021-22, which lacks some columns
    assert p21["prior_expected_goal_involvements"].isna().all()


# --- features -------------------------------------------------------------------------------

def test_future_weeks_share_latest_form():
    """Bug: weeks 2-6 of the plan saw different form numbers from week 1."""
    d = pd.DataFrame({"season": "s", "element": 1, "total_points": [4.0, 8.0, np.nan, np.nan, np.nan],
                      "kickoff_time": [f"2026-01-0{i}" for i in range(1, 6)],
                      "future": [False, False, True, True, True]})
    out, _ = M.rolling_features(d, ["season", "element"], ["total_points"], (3, 6))
    fut = out[out.future]
    assert fut["total_points_r3"].nunique() == 1 and fut["total_points_r6"].nunique() == 1


def test_missing_odds_estimate_separates_strong_and_weak_teams():
    """Bug: the fallback for matches without odds barely told City from an average side."""
    rows = []
    for h, a, hg, ag in [("Strong", "Mid", 2.4, 0.8), ("Mid", "Strong", 0.9, 2.1), ("Weak", "Mid", 1.0, 1.6),
                         ("Mid", "Weak", 1.8, 0.9), ("Strong", "Weak", 2.8, 0.6), ("Weak", "Strong", 0.7, 2.5)] * 3:
        rows.append(dict(season="2026-27", home=h, away=a, home_goals=hg, away_goals=ag))
    predict = M.market_ratings(pd.DataFrame(rows), "2026-27")
    strong_away, weak_home = predict(["Strong"], ["Weak"], [0])[0], predict(["Weak"], ["Strong"], [1])[0]
    assert strong_away > 1.8 and weak_home < 1.0


# --- calibration and availability -----------------------------------------------------------

def test_calibration_rescales_without_ties():
    """Bugs: predictions were ~15-20% too low; the first fix (isotonic) gave many players the exact
    same number so the planner couldn't tell a £7m player from a £5m one."""
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 5, 20000)
    actual = raw * 1.2 + rng.normal(0, 1, raw.size)
    calib = {3: M.smooth_calibration(raw, actual)}
    test = np.linspace(1, 4.5, 50)
    out = M.calibrate(calib, test, np.full(50, 3))
    assert np.all(np.diff(out) > 0)  # strictly rising: no ties
    assert out[-1] == pytest.approx(4.5 * 1.2, abs=0.35)


def boot_like():
    now = datetime.now(timezone.utc)
    events = [{"id": g, "deadline_time": (now + timedelta(days=7 * (g - 10))).isoformat()} for g in range(10, 16)]
    return events


def test_suspension_only_misses_next_week():
    """Bug: suspended players were set to 0 for the whole 6-week plan."""
    out = pd.DataFrame({g: [5.0] for g in range(10, 16)}, index=[1])
    el = [{"id": 1, "status": "s", "chance_of_playing_next_round": 0, "news": "Suspended until 15 Nov"}]
    res = M.apply_availability(out, el, boot_like(), 10)
    assert res.at[1, 10] == 0 and res.at[1, 12] == 5.0


def test_injury_with_return_date():
    """'Expected back' dates zero the weeks before the return, not after."""
    back = (datetime.now(timezone.utc) + timedelta(days=15)).strftime("%d %b")
    out = pd.DataFrame({g: [5.0] for g in range(10, 16)}, index=[1])
    el = [{"id": 1, "status": "i", "chance_of_playing_next_round": 0, "news": f"Hamstring - Expected back {back}"}]
    res = M.apply_availability(out, el, boot_like(), 10)
    assert res.at[1, 10] == 0 and res.at[1, 11] == 0 and res.at[1, 14] == 5.0


def test_player_who_left_is_zero():
    out = pd.DataFrame({g: [5.0] for g in range(10, 16)}, index=[1])
    el = [{"id": 1, "status": "u", "chance_of_playing_next_round": None, "news": "Joined X on loan"}]
    assert (M.apply_availability(out, el, boot_like(), 10).loc[1] == 0).all()


# --- your squad -----------------------------------------------------------------------------

def test_free_hit_week_uses_previous_squad():
    """Bug: the importer read your temporary free hit team as your real squad."""
    assert real_squad_gw(12, "freehit") == 11
    assert real_squad_gw(12, "bboost") == 12 and real_squad_gw(12, None) == 12


def test_purchase_price_from_week_you_joined():
    """Bug: players held since joining used their GW1 price, not the price when you joined."""
    hist = [{"round": 1, "value": 60}, {"round": 5, "value": 63}, {"round": 6, "value": 64}]
    assert purchase_from_history(hist, 5, 64) == 63
    assert purchase_from_history(hist, 1, 64) == 60


# --- planner --------------------------------------------------------------------------------

def test_bench_boost_still_starts_best_xi():
    """Bug: in a bench boost week the planner listed random players as starters (Haaland benched)."""
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    star = next(i for i in owned if players.pos[i] == 4)
    pred.loc[star] = 9.0
    plan = solve(pred, players, owned, 0.0, 1, {"bboost": [(1, 19)]}, CFG, active=("bboost",))
    assert plan.weeks[0].chip == "bboost" and star in plan.weeks[0].xi


def test_team_news_times():
    """Expected news times follow press-conference days and are compared against the deadline."""
    sun = pd.Timestamp("2026-11-08 14:00", tz="Europe/London")
    sat = pd.Timestamp("2026-11-07 15:00", tz="Europe/London")
    assert team_news.expected_time(sun).day_name() == "Friday"
    assert team_news.expected_time(sat).day_name() == "Friday"
    deadline = pd.Timestamp("2026-11-06 18:30", tz="Europe/Dublin")
    early = pd.Timestamp("2026-11-05 15:00", tz="Europe/Dublin")
    sym, _ = team_news.news_state({"updated": False, "kickoff": sun}, deadline, early)
    assert sym == "⏳"
    late = pd.Timestamp("2026-11-06 18:00", tz="Europe/Dublin")
    sym, txt = team_news.news_state({"updated": False, "kickoff": sun}, deadline, late)
    assert sym == "✅" and "no changes" in txt


@pytest.mark.slow
@pytest.mark.needs_data
def test_planner_runs_end_to_end():
    """Bug: a variable in the report loop shadowed a function and crashed the report.
    Runs the real planner on the current data and checks the report comes out."""
    import os
    import tempfile
    reports = sorted(os.listdir("reports"))
    stamps = {f: os.path.getmtime(os.path.join("reports", f)) for f in reports}
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, "-m", "fpl.planner"], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, FPL_REPORT_DIR=tmp))
        assert os.listdir(tmp), "the test run's report should go to the temporary folder"
    # Bug: this test used to overwrite your real report in reports/ (the GW12 plan, 27 Nov)
    assert sorted(os.listdir("reports")) == reports
    assert all(os.path.getmtime(os.path.join("reports", f)) == stamps[f] for f in reports)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "DEADLINE" in r.stdout and "Team news check" in r.stdout
    # Bug: "free transfers 4" read as 4 transfers being made when only 3 were; the line must say
    # how many are made and how many free transfers are used vs saved
    import re
    for made, used, avail, saved in re.findall(
            r"\*\*(\d+) transfer\(s\)\*\* · free transfers: using (\d+) of (\d+), saving (\d+)", r.stdout):
        assert int(used) + int(saved) == int(avail) and int(used) <= int(made)


def test_differential_cap_never_benches_a_better_owned_player():
    """Bug: the differential cap applied to the starting XI, so with 4 differentials already
    starting, Vuskovic (owned by 1 rival, 4.5 pts) was benched for Gabriel (4.2 pts)."""
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    defs = [i for i in owned if players.pos[i] == 2]
    pred.loc[defs] = 4.2
    better = defs[0]
    pred.loc[better] = 4.5
    others = [i for i in owned if i != better][:4]
    ownership = {i: 1.0 for i in owned}
    for i in others + [better]:
        ownership[i] = 0.0  # 5 differentials owned, cap of 4
    rivals = dict(ownership=ownership, captaincy={}, risk=0.6, max_differentials=4, owned_by_at_most=1 / 7)
    haul = pred * 0 + 0.05
    plan = solve(pred, players, owned, 0.0, 1, {}, CFG, haul=haul, rivals=rivals)
    assert better in plan.weeks[0].xi


def test_popular_players_are_not_benched_for_swing():
    """Bug: the swing bonus penalised starting players rivals own, so Rogers (4.5, owned by all
    rivals) was benched for Anderson (3.4, owned by none)."""
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    mids = [i for i in owned if players.pos[i] == 3]
    popular, differential = mids[0], mids[1]
    pred.loc[mids] = 1.0
    pred.loc[popular], pred.loc[differential] = 4.5, 3.4
    ownership = {i: 0.5 for i in owned}
    ownership[popular], ownership[differential] = 1.0, 0.0
    haul = pred * 0 + 0.02
    haul.loc[popular] = 0.15
    rivals = dict(ownership=ownership, captaincy={popular: 1.0}, risk=1.0, max_differentials=4, owned_by_at_most=1 / 7)
    plan = solve(pred, players, owned, 0.0, 0, {}, CFG, haul=haul, rivals=rivals)
    assert popular in plan.weeks[0].xi


def test_big_score_chance_scaled_by_chance_of_playing():
    """Bug: Bruno at 75% (illness) kept his full 21.5% chance of 10+ in the differential bonus."""
    haul = pd.DataFrame({"gw12": [0.2, 0.2, 0.2], "gw13": [0.1, 0.1, 0.1]}, index=[1, 2, 3])
    points = pd.DataFrame({"gw12": [4.0, 4.0, 0.0], "gw13": [4.0, 4.0, 4.0]}, index=[1, 2, 3])
    chance = pd.Series({1: 75, 2: None, 3: 0})
    out = M.haul_availability(haul, points, chance)
    assert out.at[1, "gw12"] == pytest.approx(0.15) and out.at[2, "gw12"] == pytest.approx(0.2)
    assert out.at[3, "gw12"] == 0 and out.at[1, "gw13"] == pytest.approx(0.1)


def test_rival_bench_players_not_counted_as_owned():
    """Bug: 28 of 105 rival picks were on their benches but counted as owned."""
    from fpl.rivals import ownership_from_picks
    rival_a = [{"element": 1, "multiplier": 2, "is_captain": True}, {"element": 2, "multiplier": 0, "is_captain": False}]
    rival_b = [{"element": 2, "multiplier": 1, "is_captain": False}]  # bench boost: bench players count
    own, cap = ownership_from_picks([rival_a, rival_b])
    assert own == {1: 1, 2: 1} and cap == {1: 1}


def test_free_hit_squad_respects_differential_cap():
    """Bug: the differential cap only applied to the real squad, so a free hit could hold any number."""
    players, pred = league()
    owned = {i: 5.0 for i in squad(players)}
    ownership = {i: 1.0 for i in owned}  # rivals own your squad; everyone else is a differential
    pred.loc[[i for i in players.index if i not in owned]] = 6.0
    rivals = dict(ownership=ownership, captaincy={}, risk=0.5, max_differentials=2, owned_by_at_most=1 / 7)
    plan = solve(pred, players, owned, 0.0, 1, {"freehit": [(1, 19)]}, CFG, active=("freehit",),
                 haul=pred * 0 + 0.05, rivals=rivals)
    w = plan.weeks[0]
    assert w.chip == "freehit" and sum(ownership.get(i, 0) <= 1 / 7 for i in w.playing) <= 2


def _refresh_sandbox(tmp_path, fail_on):
    import os
    import shutil
    (tmp_path / "scripts").mkdir()
    (tmp_path / "data" / "es").mkdir(parents=True)
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    shutil.copy("scripts/refresh_data.sh", tmp_path / "scripts")
    py = tmp_path / ".venv" / "bin" / "python"
    py.write_text('#!/bin/sh\n[ "$1" = "-m" ] && echo http://x || printf "1\\n2\\n"\n')
    curl = tmp_path / "curl"
    curl.write_text('#!/bin/sh\nfor a; do [ "$p" = "-o" ] && out=$a; p=$a; done\n'
                    f'case "$p" in *{fail_on}*) echo "curl: (22) error 503" >&2; exit 22;; esac\n'
                    'echo new > "$out"\n')
    py.chmod(0o755)
    curl.chmod(0o755)
    for f in ("boot.json", "es/1.json", "es/2.json"):
        (tmp_path / "data" / f).write_text("old")
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    return subprocess.run(["sh", "scripts/refresh_data.sh"], cwd=tmp_path, env=env, capture_output=True, text=True)


def test_one_failed_player_does_not_stop_the_download(tmp_path):
    """Bug: one failed request out of ~676 ended the run with 'Could not download FPL data'."""
    r = _refresh_sandbox(tmp_path, "element-summary/2")
    assert r.returncode == 0 and "1 player histories failed" in r.stderr
    assert (tmp_path / "data/es/1.json").read_text() == "new\n"
    assert (tmp_path / "data/es/2.json").read_text() == "old"


def test_failed_main_download_says_why_and_keeps_old_data(tmp_path):
    """Bug: a failed download gave no reason."""
    r = _refresh_sandbox(tmp_path, "bootstrap-static")
    assert r.returncode != 0 and "503" in r.stderr
    assert (tmp_path / "data/boot.json").read_text() == "old"
