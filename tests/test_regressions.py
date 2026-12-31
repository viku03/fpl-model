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
    past = (datetime.now(timezone.utc) - timedelta(days=5)).strftime("%d %b")
    out = pd.DataFrame({g: [5.0] for g in range(10, 16)}, index=[1])
    el = [{"id": 1, "status": "s", "chance_of_playing_next_round": 0, "news": f"Suspended until {past}"}]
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
    assert sym == "☑️" and "assumed no change" in txt  # a guess, not confirmed news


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
    # Bugs from the Dec audit: transfer gains counted weeks before the transfer, the free hit squad was hidden,
    # and "next best captains" assumed the captain was the top prediction
    for week in re.split(r"\n## GW", r.stdout)[1:]:
        g = week.split(":")[0]
        assert all(f == g for f in re.findall(r"  - Over GW(\d+)-", week))
        if "Chip: **Free hit**" in week:
            assert "### Free hit squad" in week and "**IN**" in week
        cap = re.search(r"\*\*Captain:\*\* (.+?) \(", week)
        nxt = re.search(r"Next best captains: (.+?) [\d.]+", week)
        assert not (cap and nxt and cap.group(1) == nxt.group(1))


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
    assert w.chip == "freehit" and sum(ownership.get(i, 0) <= 1 / 7 for i in w.xi) <= 2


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


@pytest.fixture
def in_december(monkeypatch):
    real = M.expected_back
    monkeypatch.setattr(M, "expected_back", lambda news: real(news, datetime(2026, 12, 5, tzinfo=timezone.utc)))


def test_suspension_zeroes_every_week_until_the_ban_ends(in_december):
    """Bug: only "Expected back" dates were read, so a ban until 13 Dec counted for GW14 only."""

    events = [{"id": g, "deadline_time": t} for g, t in
              ((14, "2026-12-05T11:00:00Z"), (15, "2026-12-12T13:30:00Z"), (16, "2026-12-19T11:00:00Z"))]
    els = [{"id": 1, "status": "s", "chance_of_playing_next_round": 0, "news": "Suspended until 13 Dec"}]
    out = M.apply_availability(pd.DataFrame({14: [4.0], 15: [4.0], 16: [4.0]}, index=[1]), els, events, 14)
    assert list(out.loc[1]) == [0, 0, 4.0]


def test_calibration_never_stretches_top_picks():
    """Bug: the last two bins' slope (1.23 for MID) was extrapolated, adding ~0.65 to the best players."""
    calib = {3: (np.array([1.0, 3.0, 4.0]), np.array([1.0, 3.5, 4.8]))}  # slope 1.3 at the top
    assert M.calibrate(calib, [5.0], [3])[0] == pytest.approx(5.8)


def _history(minutes, start="2026-10-01"):
    ko = pd.date_range(start, periods=len(minutes), freq="7D", tz="UTC")
    return pd.DataFrame({"element": 1, "kickoff_time": ko.strftime("%Y-%m-%dT%H:%M:%SZ"), "minutes": minutes,
                         **{c: 5.0 for c in M.STATS if c != "minutes"}})


def test_injured_games_dont_count_as_benchings():
    """Bug: 0 minutes while injured looked like being dropped, for all 6 future weeks."""
    d = _history([90, 90, 90, 40, 0, 0])  # hurt in game 4, flagged 2 days later, still out
    out = M.mark_injury_absences(d, [{"id": 1, "news": "Knee injury", "news_added": "2026-10-24T12:00:00Z"}])
    assert out["minutes"].isna().tolist() == [False, False, False, True, True, True]


def test_returned_player_keeps_later_benchings():
    """A cleared flag dates the clearing: the injury run before it goes, benchings after it stay."""
    d = _history([90, 0, 0, 90, 0])
    out = M.mark_injury_absences(d, [{"id": 1, "news": "", "news_added": "2026-10-20T12:00:00Z"}])
    assert out["minutes"].isna().tolist() == [False, True, True, False, False]


def test_fit_player_with_old_flag_untouched():
    d = _history([90, 90, 30, 90])
    out = M.mark_injury_absences(d, [{"id": 1, "news": "", "news_added": "2026-09-01T12:00:00Z"}])
    assert not out["minutes"].isna().any()


def test_form_skips_blanked_games():
    """With injury games blanked, a player still out keeps his last-3 form instead of having none."""
    d = pd.DataFrame({"season": "s", "element": 1, "kickoff_time": [f"2026-01-0{i}" for i in range(1, 7)],
                      "total_points": [3.0, 6.0, 9.0, np.nan, np.nan, np.nan],
                      "future": [False] * 5 + [True]})
    out, _ = M.rolling_features(d, ["season", "element"], ["total_points"], (3,))
    assert out.loc[5, "total_points_r3"] == pytest.approx(6.0)
    assert out.loc[4, "total_points_r3"] == pytest.approx(6.0)


def test_rest_days_count_an_unplayed_league_game(monkeypatch):
    """Bug: a GW13 game not yet played (Spurs v Fulham, 3 Dec) was missing, so GW14 showed 7 days' rest."""
    monkeypatch.setattr(M, "team_name", {1: "Spurs", 2: "Fulham"})
    monkeypatch.setattr(M, "fixtures", [{"team_h": 1, "team_a": 2, "kickoff_time": "2026-12-03T20:00:00Z"},
                                        {"team_h": 1, "team_a": 2, "kickoff_time": "2026-12-20T15:00:00Z"}])
    d = pd.DataFrame({"season": "x", "team": "Spurs", "kickoff_time": ["2026-11-29T15:00:00Z", "2026-12-06T16:30:00Z"]})
    out, _ = M.congestion(d)
    assert out.loc[1, "rest_days"] == pytest.approx(2.85, abs=0.01)
    assert out.loc[1, "days_to_next"] == pytest.approx(13.94, abs=0.01)  # a game after the horizon counts too


def test_last_season_rate_unknown_with_few_minutes(tmp_path, monkeypatch):
    """Bug: a player with 0 minutes last season got a per-90 rate of 0 instead of 'unknown'."""
    (tmp_path / "data").mkdir()
    pd.DataFrame({"code": [1, 2], "minutes": [0, 900], "starts": [0, 10], "total_points": [0, 40],
                  "expected_goal_involvements": [0, 2.0], "bps": [0, 150]}).to_csv(tmp_path / "data/raw_2025-26.csv")
    monkeypatch.chdir(tmp_path)
    p = M.load_prior("2026-27").set_index("code")
    assert np.isnan(p.at[1, "prior_total_points"]) and p.at[2, "prior_total_points"] == pytest.approx(4.0)


def test_backtest_calibration_never_sees_the_replayed_season():
    """Bug: the backtest calibrated with seasons it then scored, which flattered every setting chosen by it."""
    import ast
    src = open("experiments/backtest.py").read()
    assert "open(\"data/calibration.pkl\"" not in src
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "calibration_seasons")
    ns = {"M": M}
    exec(compile(ast.Module([fn], []), "backtest", "exec"), ns)
    for s in ("2024-25", "2025-26"):
        assert s not in ns["calibration_seasons"](s) and ns["calibration_seasons"](s)


@pytest.mark.needs_data
def test_cup_download_gives_up_and_keeps_cached_days(tmp_path, monkeypatch):
    """Bug: a throttled cup feed hung the weekly run for 10+ minutes; a failed day was dropped entirely."""
    from fpl import cups
    monkeypatch.setattr(cups, "CACHE", str(tmp_path))
    day = cups.today
    cached = tmp_path / f"cl_{day:%Y%m%d}.json"
    cached.write_text("[]")
    monkeypatch.setattr(cups, "STARTED", 0)  # budget long gone
    calls = []
    monkeypatch.setattr(cups.urllib.request, "urlopen", lambda *a, **k: calls.append(1) or 1 / 0)
    assert cups.fetch("cl", day) == str(cached) and not calls
    assert cups.fetch("el", day) is None and not calls  # nothing cached: skipped, not retried for minutes


def test_snapshot_saves_only_changes(tmp_path):
    # FPL keeps no flag/price history: the snapshot must record each change once, with its time
    from fpl import snapshot as S
    el = lambda **k: dict(dict(id=1, web_name="A", status="a", news="", now_cost=50, penalties_order=None), **k)
    boot = {"events": [{"id": 14, "is_next": True}], "elements": [el(), el(id=2, web_name="B")]}
    assert S.save_players(boot, "t1", tmp_path) == 2
    assert S.save_players(boot, "t2", tmp_path) == 0  # nothing changed
    boot["elements"][0] = el(status="d", news="Knock - 75% chance of playing", penalties_order=1)
    assert S.save_players(boot, "t3", tmp_path) == 1
    import csv
    rows = list(csv.DictReader(open(tmp_path / "players.csv")))
    assert [(r["seen"], r["id"], r["status"]) for r in rows] == [("t1", "1", "a"), ("t1", "2", "a"), ("t3", "1", "d")]
    assert rows[-1]["penalties_order"] == "1" and rows[-1]["event"] == "14"
    assert S.save_setpieces({"teams": [1]}, "t1", tmp_path) and not S.save_setpieces({"teams": [1]}, "t2", tmp_path)


def test_crowd_features_scale_free_and_known_at_deadline():
    # Friday's part-way transfer counts must look like final ones (shares), and every future week must use the
    # next deadline's numbers, not a later week's
    import pandas as pd
    from fpl import model as M
    rows = []
    for gw, fut in ((13, False), (14, True), (15, True)):
        for el, tin, tout in ((1, 900, 100), (2, 100, 900)):
            k = 1 if gw == 13 else (0.3 if gw == 14 else 7)  # gw14: 30% of a round's transfers so far
            rows.append(dict(season="s", element=el, GW=gw, kickoff_time=f"2026-12-{gw:02d}", future=fut,
                             transfers_in=tin * k, transfers_out=tout * k, transfers_balance=(tin - tout) * k,
                             selected=50 if el == 1 else 10))
    d, f = M.crowd_features(pd.DataFrame(rows))
    a = d.set_index(["element", "GW"])
    assert abs(a.loc[(1, 13), "crowd_net"] - a.loc[(1, 14), "crowd_net"]) < 1e-9  # same share, different counts
    assert (a.loc[(1, 15), M.CROWD] == a.loc[(1, 14), M.CROWD]).all()  # GW15 uses the GW14 (next deadline) values
    assert a.loc[(1, 13), "crowd_own"] > a.loc[(2, 13), "crowd_own"]


def test_deadline_wait():
    import datetime as dt
    from fpl.deadline import next_deadline, wait_seconds
    utc = dt.timezone.utc
    boot = {"events": [{"deadline_time": "2026-11-28T11:00:00Z"}, {"deadline_time": "2026-12-05T11:00:00Z"}]}
    now = dt.datetime(2026, 12, 4, 21, 0, tzinfo=utc)
    d = next_deadline(boot, now)
    assert d == dt.datetime(2026, 12, 5, 11, 0, tzinfo=utc)  # skips the past one
    assert wait_seconds(d, now, 90) == (12 * 60 + 30) * 60  # 09:30 next morning
    assert wait_seconds(d, dt.datetime(2026, 12, 5, 10, 0, tzinfo=utc), 90) == 0  # already inside the window


def test_benchmark_uses_last_prediction_before_deadline(tmp_path, monkeypatch):
    import pandas as pd
    from fpl import benchmark as B
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/history").mkdir(parents=True)
    for stamp, v in (("2026-12-04T2000Z", 1.0), ("2026-12-05T0930Z", 2.0), ("2026-12-05T1200Z", 9.0)):
        pd.DataFrame({"pred": [v]}, index=pd.Index([7], name="element")).to_csv(f"data/history/pred-gw14-{stamp}.csv")
    got = B.ours(14, pd.Timestamp("2026-12-05T11:00Z"))
    assert got.loc[7] == 2.0  # the 09:30 run, not the one after the deadline
    act = pd.DataFrame({"pts": [6, 1], "mins": [90, 90]}, index=pd.Index([7, 8], name="element"))
    s = B.score(pd.Series({7: 5.5, 8: 1.0}), act, pd.Series({7: 3, 8: 3}, name="pos"))
    assert s["players"] == 2 and s["hit5"] == 1.0 and abs(s["mae"] - 0.25) < 1e-9


def test_rival_free_hit_squad_is_not_their_real_one():
    """Bug: a rival's one-week free hit team from GW15 was used as their squad when planning GW16."""
    from fpl.rivals import real_picks
    weeks = {16: dict(active_chip="freehit", picks=["one week only"]), 15: dict(active_chip=None, picks=["real"])}
    fetch = lambda path: weeks[int(path.split("/")[3])]
    assert real_picks(1, 16, fetch) == ["real"]
    assert real_picks(1, 15, fetch) == ["real"]


def test_rival_chips_left_by_half():
    from fpl.rivals import chips_left
    rules = [dict(name=n, start_event=a, stop_event=b) for n in ("freehit", "3xc") for a, b in ((1, 19), (20, 38))]
    used = [dict(name="freehit", event=15)]
    assert chips_left(rules, used, 17) == ["3xc"]
    assert chips_left(rules, used, 20) == ["freehit", "3xc"]


def test_inactive_rivals_do_not_count_in_ownership():
    # Alanutd/Team horus stopped making transfers in GW8 but their picks still steered differentials
    from fpl.rivals import is_active, rival_weight, ownership_from_picks
    stale = [{"event": g, "event_transfers": 0} for g in range(9, 17)]
    live = stale[:-1] + [{"event": 16, "event_transfers": 1}]
    assert not is_active(stale, 16) and is_active(live, 16)
    # a wildcard week shows 0 transfers in the history, so a recent chip must count as playing
    assert is_active(stale, 16, chips=[{"name": "wildcard", "event": 15}])
    assert not is_active(stale, 16, chips=[{"name": "wildcard", "event": 9}])
    assert rival_weight(False, 900, 938, 22) == 0.0
    assert rival_weight(True, 981, 938, 22) == 1.0
    assert rival_weight(True, 1081, 938, 22) == 0.5  # Moyes: 143 behind needs 6.5 a week
    pick = lambda e: [{"element": e, "multiplier": 1, "is_captain": False}]
    own, _ = ownership_from_picks([pick(1), pick(2), pick(3)], [0.0, 1.0, 0.5])
    assert own.get(1, 0) == 0 and own[2] == 1.0 and own[3] == 0.5


def test_likely_range_widens_with_the_captain_and_chips():
    """The report gave one number, so a normal 45 after "55 predicted" looked like the model had broken."""
    from fpl.solver import Week, likely_range
    week = lambda chip=None: Week(1, chip, [], [], list(range(1, 12)), [12, 13, 14, 15], 1, 2, [], [], 0, 1, 0.0, 60.0)
    width = lambda w, p=5.0: likely_range(w, lambda i: p)[1] - 60
    low, high = likely_range(week(), lambda i: 5.0)
    assert abs((low + high) / 2 - 60) < 1e-9
    assert abs(width(week()) - (14 * (3.65 * 5 - 1.8)) ** 0.5) < 1e-9  # 10 starters + captain doubled (2 x 2)
    assert width(week()) < width(week("bboost")) < width(week("3xc"))
    assert width(week(), 0.0) == 0  # players predicted 0 never give a negative variance


def _script_sandbox(tmp_path, planner):
    """A copy of the run scripts with a fake python: `planner` is what it does when asked for the plan."""
    import os
    import shutil
    import time
    for d in ("scripts", ".venv/bin", "reports"):
        (tmp_path / d).mkdir(parents=True)
    shutil.copy("run.sh", tmp_path)
    shutil.copy("scripts/run_before_deadline.sh", tmp_path / "scripts")
    fakes = {"scripts/refresh_data.sh": "exit 0", "caffeinate": 'shift; exec "$@"', "osascript": "exit 0",
             ".venv/bin/python": f'case "$2" in fpl.planner) {planner} ;; fpl.deadline) echo 0 ;; esac'}
    for path, body in fakes.items():
        (tmp_path / path).write_text(f"#!/bin/sh\n{body}\n")
        (tmp_path / path).chmod(0o755)
    old = tmp_path / "reports/plan-GW1-old.md"
    old.write_text("old")
    os.utime(old, (time.time() - 3600,) * 2)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    return lambda cmd: subprocess.run(["sh", cmd], cwd=tmp_path, env=env, capture_output=True, text=True)


def test_crashed_planner_is_not_announced_as_plan_ready(tmp_path):
    """Bug: run.sh ignored a planner crash, so the deadline script said "Plan ready" and named an old plan."""
    run = _script_sandbox(tmp_path, "exit 1")
    assert run("run.sh").returncode != 0
    r = run("scripts/run_before_deadline.sh")
    assert r.returncode != 0 and "Run failed" in r.stdout and "plan-GW1-old" not in r.stdout


def test_only_a_plan_from_this_run_is_announced(tmp_path):
    run = _script_sandbox(tmp_path / "none", "exit 0")  # finishes but writes nothing
    r = run("scripts/run_before_deadline.sh")
    assert r.returncode != 0 and "Run failed" in r.stdout
    run = _script_sandbox(tmp_path / "new", "echo new > reports/plan-GW2-new.md")
    r = run("scripts/run_before_deadline.sh")
    assert r.returncode == 0 and "Plan ready: reports/plan-GW2-new.md" in r.stdout


def test_report_warns_when_the_gameweek_has_no_odds():
    """Bug: GW19's predictions used estimated odds two days before the deadline and the report didn't say so."""
    from fpl.checks import matches_without_odds, report_warnings
    names = {1: "Man Utd", 2: "Spurs", 3: "Arsenal", 4: "Everton"}
    fixtures = [dict(event=19, team_h=1, team_a=2), dict(event=19, team_h=3, team_a=4), dict(event=20, team_h=2, team_a=3)]
    odds = pd.DataFrame([("2026-27", "Man United", "Tottenham"), ("2025-26", "Arsenal", "Everton"),
                         ("2026-27", "Everton", "Arsenal")], columns=["season", "home", "away"])
    # the odds data's own club names count; last season's match and the reverse fixture don't
    missing = matches_without_odds(fixtures, names, odds, 19, "2026-27")
    assert missing == [("Arsenal", "Everton")]
    assert "1 of 2 matches (Arsenal v Everton)" in report_warnings(19, 2, missing, 19, 18)[0]
    assert "any match" in report_warnings(19, 2, matches_without_odds(fixtures, names, odds[:0], 19, "2026-27"), 19, 18)[0]
    assert report_warnings(19, 2, [], 19, 18) == [] and report_warnings(19, 2, [], 19, None) == []


def test_report_warns_about_an_old_squad_or_old_rivals():
    """Bug: when a download failed the plan used last week's squad or rivals without saying so."""
    from fpl.checks import report_warnings
    assert "made for GW18, not GW19" in report_warnings(19, 10, [], 18, 18)[0]
    assert "not marked" in report_warnings(19, 10, [], None, 18)[0]
    assert "from GW17" in report_warnings(19, 10, [], 19, 17)[0]


def test_return_dates_use_the_nearest_year():
    """Bug: "Expected back 28 Dec" read on 1 January meant next December, so he got 0 for the whole plan."""
    at = lambda *d: datetime(*d, tzinfo=timezone.utc)
    assert M.expected_back("Knock - Expected back 28 Dec", at(2027, 1, 1)) == at(2026, 12, 28)
    assert M.expected_back("Suspended until 2 Jan", at(2026, 12, 31)) == at(2027, 1, 2)
    assert M.expected_back("Knee - Expected back 10 Apr", at(2026, 12, 31)) == at(2027, 4, 10)
    assert M.expected_back("Knee - Expected back 29 Feb", at(2027, 2, 1)) == at(2028, 2, 29)  # no crash


def test_ban_that_ends_between_the_deadline_and_the_match(in_december):
    """Bug: Onyeka was suspended until 6 Jan, the day Coventry played, but the 5 Jan deadline ruled him out."""
    events = [{"id": g, "deadline_time": t} for g, t in
              ((19, "2027-01-01T18:30:00Z"), (20, "2027-01-05T18:00:00Z"), (21, "2027-01-16T11:00:00Z"))]
    game = lambda gw, t: dict(event=gw, kickoff_time=t, team_h=1, team_a=2)
    fixtures = [game(19, "2027-01-02T15:00:00Z"), game(20, "2027-01-06T19:30:00Z"), game(21, "2027-01-16T15:00:00Z"),
                game(None, None)]
    points = pd.DataFrame({19: [4.0], 20: [4.0], 21: [4.0]}, index=[1])
    player = lambda status, news: [dict(id=1, team=1, status=status, chance_of_playing_next_round=0, news=news)]
    run = lambda els, fx=fixtures: list(M.apply_availability(points, els, events, 19, fx).loc[1])
    assert run(player("s", "Suspended until 6 Jan")) == [0, 4.0, 4.0]
    assert run(player("s", "Suspended until 7 Jan")) == [0, 0, 4.0]
    # injury dates are guesses that keep moving, so they still go by the deadline
    assert run(player("i", "Knock - Expected back 6 Jan")) == [0, 0, 4.0]
    # a double gameweek with the ban covering the first match counts the second only
    assert run(player("s", "Suspended until 6 Jan"), fixtures + [game(20, "2027-01-05T19:30:00Z")]) == [0, 2.0, 4.0]


def test_injured_with_no_return_date_is_not_back_in_two_weeks():
    """Bug: he got half points next week but one and full points after that; only 5% and 16% had actually played."""
    out = pd.DataFrame({g: [5.0] for g in range(10, 16)}, index=[1])
    el = [{"id": 1, "status": "i", "chance_of_playing_next_round": 0, "news": "Knee injury - Unknown return date"}]
    assert list(M.apply_availability(out, el, boot_like(), 10).loc[1]) == [0, 0.5, 1.25, 2.0, 2.5, 3.0]


def test_loan_player_only_misses_the_match_against_his_own_club():
    """Bug: "Ineligible to face parent club" (Grealish, Marmoush) set every week of the plan to 0."""
    soon = (datetime.now(timezone.utc) + timedelta(days=4)).strftime("%d %b")
    out = pd.DataFrame({g: [5.0] for g in range(10, 16)}, index=[1])
    el = dict(id=1, status="n", chance_of_playing_next_round=0,
              news=f"Ineligible to face parent club - Expected back {soon}")
    assert list(M.apply_availability(out, [el], boot_like(), 10).loc[1]) == [0, 5, 5, 5, 5, 5]
    el["news"] = "Not registered"
    assert (M.apply_availability(out, [el], boot_like(), 10).loc[1] == 0).all()


def test_double_gameweek_chance_of_ten_counts_both_matches_together():
    """Bug: the chance of 10+ in a double was "10+ in either match", 17% for the best picks when 38% got there."""
    assert 0.3 < M.double_haul(8.5) < 0.45 and M.double_haul(2.0) < 0.03


def test_broken_odds_download_keeps_the_saved_file(tmp_path, monkeypatch):
    """Bug: the odds file was overwritten as it downloaded, so a cut-off file or error page wiped the good one."""
    import io
    from fpl import odds
    head = "Div,HomeTeam,AwayTeam,AvgH\n"
    good, path = head + "E0,A,B,2\nE0,C,D,3\n", tmp_path / "odds.csv"
    path.write_text(good)
    for reply in ("<html>Service unavailable</html>", "", head + "E0,A,B,2\n"):
        monkeypatch.setattr(odds.urllib.request, "urlopen", lambda *a, r=reply, **k: io.BytesIO(r.encode()))
        with pytest.raises(ValueError):
            odds.download("http://x", str(path), keep_rows=True)
        assert path.read_text() == good and list(tmp_path.iterdir()) == [path]
    monkeypatch.setattr(odds.urllib.request, "urlopen", lambda *a, **k: io.BytesIO((good + "E0,E,F,2\n").encode()))
    odds.download("http://x", str(path), keep_rows=True)
    assert "E0,E,F" in path.read_text()


@pytest.mark.needs_data  # and sources.json, which is not in git either
def test_cup_error_reply_keeps_the_saved_day(tmp_path, monkeypatch):
    """Bug: a reply without "events" was saved as "no matches that day" over the good copy."""
    import io
    from fpl import cups
    day = cups.today
    saved = tmp_path / f"cup_{day:%Y%m%d}.json"
    saved.write_text('["match"]')
    monkeypatch.setattr(cups, "CACHE", str(tmp_path))
    monkeypatch.setitem(cups.SRC, "cups_url", "http://x/{competition}/{day}")
    monkeypatch.setattr(cups.time, "sleep", lambda s: None)
    monkeypatch.setattr(cups.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b'{"error": 1}'))
    assert cups.fetch("cup", day) == str(saved) and saved.read_text() == '["match"]'


def test_xg_of_a_player_who_went_off_injured_still_counts_for_his_team():
    """Bug: blanking his short game also took his xG out of the team's attack."""
    d = pd.DataFrame([dict(element=1, minutes=30, expected_goals="0.4", kickoff_time="2026-10-01T15:00:00Z")])
    for c in M.STATS:
        d[c] = d.get(c, 0)
    out = M.mark_injury_absences(d, [dict(id=1, news="Hamstring", news_added="2026-10-01T18:00:00Z")])
    assert np.isnan(float(out.expected_goals[0])) and out.team_xg_part[0] == 0.4


def test_report_shows_both_matches_of_a_double_gameweek():
    """Bug: only the first opponent was shown, so a double looked like one match with a very high prediction."""
    from fpl.checks import by_week_detail
    row = lambda gw, opp, home, cs: dict(element=1, GW=gw, opp=opp, was_home=home, odds_clean_sheet=cs, odds_opp_goals=1.2,
                                         odds_team_goals=1.5, euro_prev5=0, euro_next5=int(opp == "Fulham"))
    d = by_week_detail(pd.DataFrame([row(20, "Arsenal", 1, 0.25), row(20, "Fulham", 0, 0.4), row(21, "Leeds", 1, 0.3)])
                       .groupby(["element", "GW"]))
    assert d.loc[(1, 20)].match == "Arsenal (H) + Fulham (A)" and d.loc[(1, 20)].odds_clean_sheet == "25% / 40%"
    assert d.loc[(1, 20)].euro_next5 == 1
    assert d.loc[(1, 21)].match == "Leeds (H)" and d.loc[(1, 21)].odds_clean_sheet == "30%"
