"""Train the points model on past seasons and predict the next gameweeks.

Usage: python -m fpl.model [horizon] [--no-validate]"""
import glob
import json
import os
import re
import sys
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

POS = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}  # "AM" (2024-25 assistant manager) is dropped
STATS = ["total_points", "minutes", "starts", "expected_goals", "expected_assists",
         "expected_goal_involvements", "expected_goals_conceded", "bps", "bonus",
         "ict_index", "defensive_contribution", "saves", "clean_sheets", "goals_scored", "assists"]
PRIOR = ["total_points", "minutes", "starts", "expected_goal_involvements", "bps"]
PAST_SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
CURRENT_SEASON = "2026-27"
HORIZON = 6

try:
    boot = json.load(open("data/boot.json"))
    fixtures = json.load(open("data/fix.json"))
except FileNotFoundError:  # no downloaded data (e.g. CI): the pure functions still import and test
    boot, fixtures = {"events": [{"id": 1, "is_next": True}], "teams": [], "elements": []}, []
next_gw = next(e["id"] for e in boot["events"] if e["is_next"])
FUTURE_GWS = [g for g in range(next_gw, next_gw + HORIZON) if g <= 38]
team_name = {t["id"]: t["name"] for t in boot["teams"]}

# cup data club names -> FPL club names
CUP_NAMES = {"Manchester City": "Man City", "Manchester United": "Man Utd", "Tottenham Hotspur": "Spurs",
        "Nottingham Forest": "Nott'm Forest", "Brighton & Hove Albion": "Brighton", "Wolverhampton Wanderers": "Wolves",
        "Newcastle United": "Newcastle", "West Ham United": "West Ham", "AFC Bournemouth": "Bournemouth",
        "Leeds United": "Leeds", "Leicester City": "Leicester", "Luton Town": "Luton", "Sheffield United": "Sheffield Utd"}


def prev_season(season):
    a = int(season[:4]) - 1
    return f"{a}-{str(a + 1)[2:]}"


def load_prior(season):
    # per 90, not per start: a sub with one start shouldn't look elite
    r = pd.read_csv(f"data/raw_{prev_season(season)}.csv")
    nineties = (r["minutes"] / 90).clip(lower=1)
    out = pd.DataFrame({"code": r["code"]})
    for c in PRIOR:
        if c not in r:  # older files lack some columns (e.g. 2021-22 has no starts or xGI)
            out[f"prior_{c}"] = np.nan
        else:
            # under 3 full games, a per-90 rate is noise (0 minutes gave a rate of exactly 0): unknown instead
            out[f"prior_{c}"] = r[c] / 38 if c in ("minutes", "starts") else (r[c] / nineties).where(r["minutes"] >= 270)
    out["prior_minutes_total"] = r["minutes"]
    return out


def load_past(season):
    d = pd.read_csv(f"data/gw_{season}.csv")
    d = d[d["position"].isin(POS)].drop_duplicates(["element", "fixture"]).copy()  # two players were listed twice
    d["season"] = season
    d["pos"] = d["position"].map(POS)
    # opponent = the other team playing in the same fixture
    teams = d.groupby("fixture")["team"].unique()
    d["opp"] = [next((t for t in teams[f] if t != tm), None) for f, tm in zip(d["fixture"], d["team"], strict=False)]
    if "defensive_contribution" not in d:
        d["defensive_contribution"] = np.nan
    # 2022-23 only started recording xG in GW16; before that it's stored as 0, which means unknown
    xg_cols = ["expected_goals", "expected_assists", "expected_goal_involvements", "expected_goals_conceded"]
    no_xg = d.groupby("GW")["expected_goals"].transform(lambda s: (s.fillna(0) == 0).all())
    d.loc[no_xg, xg_cols] = np.nan
    code = pd.read_csv(f"data/raw_{season}.csv")[["id", "code"]]
    return d.merge(code, left_on="element", right_on="id", how="left").drop(columns="id")


def mark_injury_absences(d, elements, days=3):
    """Blank out games a player missed (or left early) because of his latest injury/ban flag.

    Without this, 0 minutes while injured reads exactly like being dropped, and the averages carry it into
    every future week (a returning player looked benched for 6 weeks; Vuskovic's 43 injured minutes did too).
    FPL only keeps the latest flag time (news_added; once a flag clears it's the clearing time), so only the
    latest spell is found: the 0-minute games around it and the short game (< 60 mins) where it started."""
    if d.empty:
        return d
    d = d.copy()
    flagged = {e["id"]: pd.Timestamp(e["news_added"]) for e in elements if e.get("news_added")}
    # a cleared flag's time is when it cleared: zeros after that are benchings, not injury
    still = {e["id"] for e in elements if e.get("news")}
    ko = pd.to_datetime(d["kickoff_time"], utc=True)
    blank = pd.Series(False, index=d.index)
    for el, rows in d.groupby("element").groups.items():
        t = flagged.get(el)
        if t is None:
            continue
        g = d.loc[rows].assign(ko=ko[rows]).sort_values("ko")
        after = g[g.ko > t] if el in still else g.iloc[:0]
        # games since the flag: blank the 0-minute ones until he plays again
        for i, r in after.iterrows():
            if r["minutes"] > 0:
                break
            blank[i] = True
        # before the flag (it may be an update to an older injury): the 0-minute run back to the game he
        # got hurt in, which counts only if he left it early
        for k, (i, r) in enumerate(g[g.ko <= t][::-1].iterrows()):
            if r["minutes"] == 0:
                blank[i] = True
            elif r["minutes"] < 60 and (k > 0 or (el in still and r["ko"] > t - pd.Timedelta(days=days))):
                blank[i] = True
                break
            else:
                break
    d["team_xg_part"] = pd.to_numeric(d["expected_goals"])  # his xG still counts for his team in the match he left hurt
    d.loc[blank, STATS] = np.nan
    return d


def load_current(blank=True):
    # blank=False keeps injury absences as the 0 minutes they were (fpl/simple.py learned from those)
    rows = []
    els = {e["id"]: e for e in boot["elements"]}
    fx = {f["id"]: f for f in fixtures}
    for path in glob.glob("data/es/*.json"):
        for h in json.load(open(path))["history"]:
            e = els[h["element"]]
            # the club they played for in that match, not their current one (summer transfers)
            f = fx[h["fixture"]]
            if not (f["finished"] or f["finished_provisional"]):
                continue  # live or not yet played: minutes so far would look like a benching
            played_for = f["team_h"] if h["was_home"] else f["team_a"]
            h.update(name=e["web_name"], pos=e["element_type"], team=team_name[played_for], code=e["code"],
                     opp=team_name[h["opponent_team"]], GW=h["round"])
            rows.append(h)
    d = pd.DataFrame(rows)
    if blank:
        d = mark_injury_absences(d, boot["elements"])
    d["season"] = CURRENT_SEASON
    # upcoming fixtures, to be predicted
    fut = []
    for f in fixtures:
        if f["event"] not in FUTURE_GWS:
            continue
        for side, other, home in (("team_h", "team_a", True), ("team_a", "team_h", False)):
            for e in boot["elements"]:
                if e["team"] == f[side]:
                    fut.append(dict(element=e["id"], code=e["code"], name=e["web_name"], pos=e["element_type"],
                                    team=team_name[f[side]], opp=team_name[f[other]], GW=f["event"],
                                    fixture=f["id"], was_home=home, kickoff_time=f["kickoff_time"],
                                    value=e["now_cost"], season=CURRENT_SEASON, future=True,
                                    # transfers so far before the next deadline (crowd_features uses shares, so
                                    # a part-way count on a Friday is on the same scale as a final one)
                                    transfers_in=e.get("transfers_in_event"), transfers_out=e.get("transfers_out_event"),
                                    transfers_balance=(e.get("transfers_in_event") or 0)
                                    - (e.get("transfers_out_event") or 0),
                                    selected=float(e.get("selected_by_percent") or 0)))
    return pd.concat([d, pd.DataFrame(fut)], ignore_index=True)


def rolling_features(d, keys, cols, windows, prefix=""):
    # only past games count; future rows all get the form as of the last real game
    real = d[~d["future"]].sort_values(keys + ["kickoff_time"])
    out = {}
    for c in cols:
        # blanked games (injury absences, unknown xG) are skipped: "last 3" = his last 3 games with data
        has = real[real[c].notna()]
        gh = has.groupby(keys)
        for w in windows:
            name = f"{prefix}{c}_r{w}" if w else f"{prefix}{c}_std"
            roll = (gh[c].rolling(w, min_periods=1) if w else gh[c].expanding()).mean()
            roll = roll.reset_index(level=list(range(len(keys))), drop=True).reindex(real.index)
            out[name] = roll.groupby([real[k] for k in keys]).ffill()
    after = pd.DataFrame(out, index=real.index)  # stats including this game
    before = after.groupby([real[k] for k in keys]).shift(1)  # stats before this game
    d = d.join(before)
    last = after.join(real[keys]).groupby(keys).last()
    fut = d["future"]
    d.loc[fut, list(out)] = d.loc[fut, keys].merge(last, left_on=keys, right_index=True, how="left")[list(out)].values
    return d, list(out)


def congestion(d):
    pl = d[["season", "team", "kickoff_time"]].drop_duplicates().assign(comp="pl")
    try:
        cups = pd.read_csv("data/cups.csv")
        cups = cups.assign(team=cups["team"].replace(CUP_NAMES), kickoff_time=cups["date"])
        cups = cups[cups["team"].isin(set(pl["team"]))][["team", "kickoff_time", "comp"]]
    except FileNotFoundError:
        cups = pd.DataFrame(columns=["team", "kickoff_time", "comp"])
    # every league fixture with a time, so an unplayed one before the next gameweek (or one after the
    # horizon) still counts for rest days (Spurs/Fulham showed 7 days' rest with a game 3 days earlier)
    league = pd.DataFrame([dict(team=team_name[f[side]], kickoff_time=f["kickoff_time"], comp="pl_other")
                           for f in fixtures if f.get("kickoff_time") for side in ("team_h", "team_a")],
                          columns=["team", "kickoff_time", "comp"])
    allm = pd.concat([pl[["team", "kickoff_time", "comp"]], cups, league], ignore_index=True)
    allm["t"] = pd.to_datetime(allm["kickoff_time"], utc=True, format="ISO8601")
    allm = allm.drop_duplicates(["team", "t"]).sort_values(["team", "t"])
    feats = []
    for team, grp in allm.groupby("team"):
        t = grp["t"].values
        is_euro = (grp["comp"] == "euro").values
        is_cup = (~grp["comp"].isin(["pl", "pl_other"])).values
        for i in np.where(grp["comp"].values == "pl")[0]:
            day = np.timedelta64(1, "D")
            prev = (t[i] - t[i - 1]) / day if i > 0 else np.nan
            nxt = (t[i + 1] - t[i]) / day if i + 1 < len(t) else np.nan
            win = lambda lo, hi, mask: int(((t - t[i] > lo * day) & (t - t[i] < hi * day) & mask).sum())
            feats.append(dict(team=team, t=grp["t"].iloc[i], rest_days=min(prev, 14), days_to_next=min(nxt, 14),
                              euro_prev5=win(-5, 0, is_euro), euro_next5=win(0, 5, is_euro),
                              cup_prev5=win(-5, 0, is_cup & ~is_euro), cup_next5=win(0, 5, is_cup & ~is_euro),
                              euro_last30=win(-30, 0, is_euro)))
    f = pd.DataFrame(feats)
    d["t"] = pd.to_datetime(d["kickoff_time"], utc=True, format="ISO8601")
    d = d.merge(f, on=["team", "t"], how="left").drop(columns="t")
    return d, ["rest_days", "days_to_next", "euro_prev5", "euro_next5", "cup_prev5", "cup_next5", "euro_last30"]


# FPL and the odds data spell some clubs differently; key() maps both to one name
SAME_CLUB = {"Man Utd": "Man United", "Spurs": "Tottenham", "Sheffield Utd": "Sheffield United",
             "Hull City": "Hull", "Coventry City": "Coventry", "Ipswich Town": "Ipswich"}


def key(team):
    return team.map(lambda t: SAME_CLUB.get(t, t))


def market_ratings(o, season):
    # log(expected goals) = home + attack(team) - defence(opponent), fitted on recent odds
    from sklearn.linear_model import Ridge
    rows = []
    for s, w in ((season, 1.0), (prev_season(season), 0.3)):
        part = o[o["season"] == s].reset_index(drop=True)
        decay = 0.97 ** (len(part) / 10 - np.arange(len(part)) / 10)  # ~10 matches per gameweek
        for r, dw in zip(part.itertuples(), decay, strict=False):
            rows.append((r.home, r.away, 1, np.log(r.home_goals), w * dw))
            rows.append((r.away, r.home, 0, np.log(r.away_goals), w * dw))
    t = pd.DataFrame(rows, columns=["att", "def", "home", "y", "w"])
    X = pd.concat([pd.get_dummies(t["att"], prefix="a"), -pd.get_dummies(t["def"], prefix="d"), t[["home"]]],
                  axis=1).astype(float)
    reg = Ridge(alpha=1.0).fit(X, t["y"], sample_weight=t["w"])

    def predict(att, dfn, home):
        q = pd.DataFrame(0.0, index=range(len(att)), columns=X.columns)
        for i, (a, b, h) in enumerate(zip(att, dfn, home, strict=False)):
            if f"a_{a}" in q:
                q.at[i, f"a_{a}"] = 1
            if f"d_{b}" in q:
                q.at[i, f"d_{b}"] = -1
            q.at[i, "home"] = h
        return np.exp(reg.predict(q))
    return predict


def odds_features(d, odds=None):
    if odds is not None:  # the season replay passes only the odds known at the time
        o = odds
    else:
        try:
            o = pd.read_csv("data/odds_goals.csv")
        except FileNotFoundError:
            o = pd.DataFrame(columns=["season", "home", "away", "home_goals", "away_goals"])
    home = np.where(d["was_home"] == 1, key(d["team"]), key(d["opp"]))
    away = np.where(d["was_home"] == 1, key(d["opp"]), key(d["team"]))
    m = pd.DataFrame({"season": d["season"].values, "home": home, "away": away}).merge(
        o, on=["season", "home", "away"], how="left")
    own = np.where(d["was_home"] == 1, m["home_goals"], m["away_goals"])
    opp = np.where(d["was_home"] == 1, m["away_goals"], m["home_goals"])
    d["odds_team_goals"], d["odds_opp_goals"] = own, opp
    need = d["odds_team_goals"].isna()
    for season in d.loc[need, "season"].unique():
        rows = need & (d["season"] == season)
        predict = market_ratings(o, season)
        team, opp_team, h = key(d.loc[rows, "team"]).values, key(d.loc[rows, "opp"]).values, d.loc[rows, "was_home"].values
        d.loc[rows, "odds_team_goals"] = predict(team, opp_team, h)
        d.loc[rows, "odds_opp_goals"] = predict(opp_team, team, 1 - h)
    d["odds_clean_sheet"] = np.exp(-d["odds_opp_goals"])
    if odds is None:
        print(f"  odds found for {np.isfinite(own).mean():.0%} of rows, rest estimated from market ratings")
    return d, ["odds_team_goals", "odds_opp_goals", "odds_clean_sheet"]


def add_features(d, odds=None):
    d = d.copy()
    d["future"] = d["future"].fillna(False).astype(bool) if "future" in d else False
    for c in STATS + ["value"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["was_home"] = d["was_home"].astype(float)
    d = d.reset_index(drop=True)
    feats = ["pos", "value", "was_home"]

    d, f = rolling_features(d, ["season", "element"], STATS, (1, 3, 6, 0))
    feats += f
    # home and away form separately (some players are much better at home)
    d, f = rolling_features(d, ["season", "element", "was_home"], ["total_points"], (5,), prefix="venue_")
    feats += f
    real = d[~d["future"]]
    n = real.groupby(["season", "element"]).cumcount()
    d["n_games"] = n.reindex(d.index)
    last_n = real.groupby(["season", "element"]).size().rename("cnt")
    fut = d["future"]
    d.loc[fut, "n_games"] = d.loc[fut, ["season", "element"]].merge(
        last_n, left_on=["season", "element"], right_index=True, how="left")["cnt"].fillna(0).values
    feats.append("n_games")

    # last season's numbers, which matter most in the first few weeks
    prior = pd.concat([load_prior(s).assign(season=s) for s in PAST_SEASONS + (CURRENT_SEASON,)])
    d = d.merge(prior, on=["season", "code"], how="left")
    feats += [c for c in prior.columns if c.startswith("prior_")]

    # team attack / defence from summed player xG per fixture (last 8 matches)
    xg = real["team_xg_part"].fillna(real["expected_goals"]) if "team_xg_part" in real else real["expected_goals"]
    t = (real.assign(expected_goals=xg).groupby(["season", "fixture", "team", "opp", "kickoff_time"])["expected_goals"]
         .sum().reset_index())
    against = t.rename(columns={"team": "opp", "opp": "team", "expected_goals": "xga"})[["season", "fixture", "team", "xga"]]
    t = t.merge(against, on=["season", "fixture", "team"]).assign(future=False)
    futt = d[fut][["season", "fixture", "team", "opp", "kickoff_time"]].drop_duplicates().assign(future=True)
    t = pd.concat([t, futt], ignore_index=True)
    t, tf = rolling_features(t, ["season", "team"], ["expected_goals", "xga"], (8,), prefix="team_")
    tf_df = t[["season", "fixture", "team"] + tf].drop_duplicates(["season", "fixture", "team"])
    d = d.merge(tf_df, on=["season", "fixture", "team"], how="left")
    of = tf_df.rename(columns={"team": "opp", tf[0]: "opp_xg", tf[1]: "opp_xga"})
    d = d.merge(of, on=["season", "fixture", "opp"], how="left")
    feats += tf + ["opp_xg", "opp_xga"]

    d, cf = congestion(d)
    feats += cf
    d, odf = odds_features(d, odds)
    feats += odf
    d, crf = crowd_features(d)
    feats += crf
    return d, feats


CROWD = ["crowd_net", "crowd_in", "crowd_out", "crowd_own", "crowd_net_r3"]


def crowd_features(d):
    """What managers did before each deadline: each player's share of all transfers in / out / net that round, and
    his ownership. It picks up leaks, press conferences and injury rumours the stats can't see (+3 best-XI pts/week
    on 2024-26, better on GW1-13 of 2026-27 too: experiments/exp_crowd.py). Played rows use their own round's
    numbers (known at that deadline); every future row gets the latest known, i.e. the next deadline's so far."""
    for c in ("transfers_balance", "transfers_in", "transfers_out", "selected"):
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
    g = d.groupby(["season", "GW"])
    allin = g["transfers_in"].transform("sum").clip(lower=1) / 100
    d["crowd_net"] = d["transfers_balance"] / allin * 100
    d["crowd_in"] = d["transfers_in"] / allin * 100
    d["crowd_out"] = d["transfers_out"] / allin * 100
    d["crowd_own"] = d["selected"] / (g["selected"].transform("sum").clip(lower=1) / 15) * 100
    order = d.sort_values(["season", "element", "kickoff_time"]).index
    s = d.loc[order]
    d.loc[order, "crowd_net_r3"] = s.groupby(["season", "element"])["crowd_net"].transform(
        lambda x: x.rolling(3, min_periods=1).mean()).values
    fut = d["future"]
    if fut.any():  # all future weeks: the values at the first one (the next deadline)
        first = d[fut].sort_values("kickoff_time").groupby(["season", "element"])[CROWD].first()
        d.loc[fut, CROWD] = first.reindex(pd.MultiIndex.from_frame(d.loc[fut, ["season", "element"]])).values
    return d, CROWD


# tuned on 2024-25, confirmed on 2025-26 (experiments/exp_tune.py): small, regularised trees
TUNED = dict(learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.5, lambda_l2=20)
PARAMS = dict(objective="regression", bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=0, **TUNED)
# squared error overrates top picks, Huber underrates them; their average is best
HUBER = dict(PARAMS, objective="huber", alpha=2.0, num_leaves=7)
SEEDS = 3


class Ensemble:
    def __init__(self, df, feats, weight=None):
        self.feats = feats
        data = lambda: lgb.Dataset(df[feats], df["total_points"], weight=weight)
        self.models = [lgb.train(dict(p, seed=s), data(), 600) for s in range(SEEDS) for p in (PARAMS, HUBER)]

    def predict(self, X):
        return np.mean([m.predict(X[self.feats] if isinstance(X, pd.DataFrame) else X) for m in self.models], axis=0)


HAUL = 10  # a "big score": the kind of week that moves you up a mini-league
HAUL_PARAMS = dict(PARAMS, objective="binary")


def train_haul(df, feats):
    return lgb.train(HAUL_PARAMS, lgb.Dataset(df[feats], (df["total_points"] >= HAUL).astype(int)), 400)


def train(df, feats, weight=None):
    return Ensemble(df, feats, weight)


# the simple model's share of every prediction. In experiments/exp_blend.py 0.6-0.8 was best in each of 2024-25,
# 2025-26 and 2026-27; shares that changed by position or by weeks ahead did no better on a season they hadn't seen
SHARE = 0.7


def simple_points(past, fut):
    """The simple model's points for each upcoming match, in fut's order."""
    from fpl import simple
    odds = pd.read_csv("data/odds_goals.csv")
    now = load_current(blank=False)
    played = simple.prepare(pd.concat([past, now[now["future"] != True]], ignore_index=True), odds)  # noqa: E712
    ask = fut[["season", "element", "code", "pos", "GW", "fixture", "kickoff_time"]].assign(
        goals_for=fut["odds_team_goals"], goals_against=fut["odds_opp_goals"], deadline_gw=next_gw)
    return simple.predict(played, simple.live_crowd(ask, played, boot["elements"], boot["total_players"]))


def report(te, label):
    reg = te[te["minutes_r3"] >= 60]
    top = reg.sort_values("pred", ascending=False).groupby("GW").head(20)
    print(f"  {label:28s} MAE {np.abs(te.pred - te.total_points).mean():.3f}  "
          f"starters Spearman {spearmanr(reg.pred, reg.total_points)[0]:.3f}  "
          f"top-20 picks avg {top.total_points.mean():.2f}")


def smooth_calibration(pred, actual, bins=25):
    # binned predicted vs actual, forced to rise; smooth so players don't tie
    q = pd.qcut(pd.Series(pred).rank(method="first"), bins, labels=False)
    df = pd.DataFrame({"p": np.asarray(pred), "a": np.asarray(actual), "q": q.values}).groupby("q").mean()
    x, y = df["p"].values, np.maximum.accumulate(df["a"].values)
    y = y + np.arange(len(y)) * 1e-3  # strictly rising
    return x, y


def calibrate(calib, pred, pos):
    pred, pos = np.asarray(pred, dtype=float), np.asarray(pos)
    out = pred.copy()
    for k, (x, y) in calib.items():
        sel = pos == k
        p = pred[sel]
        r = np.interp(p, x, y)
        # above the last bin there's no data: never stretch beyond 1 point per raw point (MID was 1.23)
        slope = min((y[-1] - y[-2]) / max(x[-1] - x[-2], 1e-6), 1.0)
        r = np.where(p > x[-1], y[-1] + (p - x[-1]) * slope, r)
        out[sel] = np.maximum(r, 0)
    return out


# share of a regular starter's points to expect 2, 3, 4... weeks ahead when he's injured with no return date. In
# GW14-18 such players played 5%, 16%, 36% and 36% of the time 2-5 weeks out (106 cases), so these are rounded up
NO_RETURN_DATE = (0.1, 0.25, 0.4, 0.5, 0.6)


def one_match_ban(e):
    # on loan and barred from playing his own club: FPL marks him unavailable, but he's back for the next match
    return e["status"] == "n" and "parent club" in (e["news"] or "")


def double_haul(points):
    """Chance of 10+ in a double gameweek from his total predicted points, fitted on 773 of them in 2024-26.
    Adding up each match's own chance missed scores like 6 + 5: it said 17% for the best picks when 38% got there."""
    return 1 / (1 + np.exp(4.83 - 0.515 * points))


def apply_availability(out, elements, events, next_gw, fixtures=()):
    # chance of playing next week, 'expected back' dates, 0 for players who left
    out = out.copy()
    els = pd.DataFrame(elements).set_index("id").reindex(out.index)
    deadline = {e["id"]: datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) for e in events}
    kickoffs = {}
    for f in fixtures:
        if f["event"] and f["kickoff_time"]:
            t = datetime.fromisoformat(f["kickoff_time"].replace("Z", "+00:00"))
            for tm in (f["team_h"], f["team_a"]):
                kickoffs.setdefault((tm, f["event"]), []).append(t)
    chance = els["chance_of_playing_next_round"].fillna(100) / 100
    out[next_gw] *= chance
    for i, e in els.iterrows():
        ban = e["status"] == "s" or one_match_ban(e)
        if e["status"] in ("u", "n") and not ban:
            out.loc[i] = 0
        elif (e["status"] in ("i", "d") or ban) and chance[i] == 0:
            back = expected_back(e["news"])
            for g in out.columns:
                games = kickoffs.get((e.get("team"), g))
                if back is not None and ban and games:
                    # a ban ends on a known day, often between the deadline and his match, so go by the matches.
                    # Not for injuries: FPL keeps moving those dates (1 of 19 played on the date, 16 of 18 for bans)
                    out.at[i, g] *= sum(t >= back for t in games) / len(games)
                elif back is not None and deadline[g] < back:
                    out.at[i, g] = 0
                elif back is None and g > next_gw and e["status"] == "i":
                    out.at[i, g] *= NO_RETURN_DATE[min(g - next_gw, len(NO_RETURN_DATE)) - 1]
    return out


def haul_availability(haul, points, chance):
    haul = haul.where(points.values > 0, 0)
    first = haul.columns[0]
    haul[first] = haul[first] * (chance.reindex(haul.index).fillna(100) / 100).values
    return haul


def expected_back(news, now=None):
    # first day he can play again: FPL writes "Expected back 22 Nov" or "Suspended until 13 Dec"
    m = re.search(r"(?:[Ee]xpected back|[Ss]uspended until) (\d{1,2} \w{3})", news or "")
    if not m:
        return None
    now = now or datetime.now(timezone.utc)
    # no year is given, so take the nearest one: "2 Jan" read in December, "28 Dec" read in January
    dates = []
    for year in (now.year - 1, now.year, now.year + 1):
        try:
            dates.append(datetime.strptime(f"{m.group(1)} {year}", "%d %b %Y").replace(tzinfo=timezone.utc))
        except ValueError:  # 29 Feb outside a leap year
            pass
    return min(dates, key=lambda d: abs(d - now)) if dates else None


def main(horizon=HORIZON, validate=True):
    global FUTURE_GWS
    FUTURE_GWS = [g for g in range(next_gw, next_gw + horizon) if g <= 38]
    past = pd.concat([load_past(s) for s in PAST_SEASONS], ignore_index=True)
    alld, feats = add_features(pd.concat([past, load_current()], ignore_index=True))
    hist = alld[~alld["future"] & alld["total_points"].notna()]

    # walk-forward: each season predicted by a model trained on earlier ones; those predictions
    # also fit the calibration (trees shrink towards the average; ranking is unchanged)
    import pickle
    if validate:
        print("Validation (players with 3+ prior games):")
        oof = []
        for i in range(1, len(PAST_SEASONS)):
            tr = hist[hist.season.isin(PAST_SEASONS[:i])]
            te = hist[hist.season == PAST_SEASONS[i]]
            te = te.assign(pred=train(tr, feats).predict(te[feats]))
            oof.append(te[["pred", "total_points", "pos"]])
            if i == len(PAST_SEASONS) - 1:
                from sklearn.metrics import roc_auc_score
                hp = train_haul(tr, feats).predict(te[feats])
                big = (te["total_points"] >= HAUL).astype(int)
                base = te["total_points_r6"].fillna(0)
                print(f"  big-score (10+) model on {PAST_SEASONS[i]}: AUC {roc_auc_score(big, hp):.3f} "
                      f"(last-6 average {roc_auc_score(big, base):.3f}); "
                      f"predicted rate {hp.mean():.3f} vs actual {big.mean():.3f}")
            te = te[te["n_games"] >= 3]
            report(te, f"model on {PAST_SEASONS[i]}")
            report(te.assign(pred=te["total_points_r6"].fillna(0)), f"last-6 avg on {PAST_SEASONS[i]}")
        oof = pd.concat(oof)
        # per position: keepers' points are lumpier than outfielders'
        calib = {k: smooth_calibration(g.pred, g.total_points) for k, g in oof.groupby("pos")}
        pickle.dump(calib, open("data/calibration.pkl", "wb"))
        oof["cal"] = calibrate(calib, oof.pred, oof.pos)
        for lo, hi in ((2, 3), (3, 4), (4, 5), (5, 7)):
            b = oof[(oof.cal > lo) & (oof.cal <= hi)]
            print(f"  calibrated {lo}-{hi} pts: predicted {b.cal.mean():.2f}, actual {b.total_points.mean():.2f} "
                  f"(raw model said {b.pred.mean():.2f})")
    calib = pickle.load(open("data/calibration.pkl", "rb"))

    # all seasons weighted equally (weighting this season up tested worse)
    final = train(hist, feats)
    fut = alld[alld["future"]].copy()
    fut["main"] = calibrate(calib, final.predict(fut[feats]), fut["pos"])
    fut["simple"] = simple_points(past, fut)
    fut["pred"] = SHARE * fut["simple"] + (1 - SHARE) * fut["main"]
    # per-fixture stats the planner quotes in its report to explain each pick
    detail = ["element", "GW", "opp", "was_home", "pred", "main", "simple", "odds_team_goals", "odds_opp_goals",
              "odds_clean_sheet", "minutes_r6", "starts_r6", "total_points_r6", "expected_goal_involvements_r6",
              "expected_goals_conceded_r6", "euro_prev5", "euro_next5"]
    fut[detail].to_csv("data/predictions_detail.csv", index=False)
    out = fut.pivot_table(index="element", columns="GW", values="pred", aggfunc="sum").reindex(columns=FUTURE_GWS).fillna(0)

    out = apply_availability(out, boot["elements"], boot["events"], next_gw, fixtures)
    out.columns = [f"gw{c}" for c in out.columns]
    out.to_csv("data/predictions.csv")
    # keep every run's next-week numbers, so fpl/benchmark.py can score them once the week is played
    os.makedirs("data/history", exist_ok=True)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H%MZ")
    saved = out.iloc[:, :1].rename(columns={out.columns[0]: "pred"})
    parts = fut[fut["GW"] == next_gw].groupby("element")[["main", "simple"]].sum()  # before injuries, to compare the two
    saved.join(parts).to_csv(f"data/history/pred-{out.columns[0]}-{stamp}.csv")

    # chance of a big score per player per gameweek (two matches in a week: their total)
    fut["haul"] = train_haul(hist, feats).predict(fut[feats])
    games = fut.groupby(["element", "GW"]).agg(p=("haul", "max"), n=("haul", "size"), points=("pred", "sum"))
    haul = games["p"].where(games["n"] == 1, double_haul(games["points"])).unstack()
    haul = haul.reindex(index=out.index, columns=FUTURE_GWS).fillna(0)
    haul.columns = out.columns
    chance = pd.DataFrame(boot["elements"]).set_index("id")["chance_of_playing_next_round"]
    haul = haul_availability(haul, out, chance)
    haul.to_csv("data/predictions_haul.csv")
    print(f"Saved data/predictions.csv for GW{FUTURE_GWS[0]}-{FUTURE_GWS[-1]}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(int(args[0]) if args else HORIZON, validate="--no-validate" not in sys.argv)
