"""The simple model: works out each player's points the way FPL gives them, then a small correction on top.

Chance of playing x his own scoring rates x how good the match looks for his team in the odds, added up over
appearance, goals, assists, clean sheets, saves, bonus, cards and defensive points. A small LightGBM model then
corrects what that misses. fpl/model.py blends it with the main model (SHARE there says how much).

Every form number is a fading average of his own past matches, across seasons, pulled towards what players at his
price usually do. Compared in experiments/exp_blend.py."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GK, DEF, MID, FWD = 1, 2, 3, 4
DEFENSIVE_POINTS_FROM = "2025-26"  # the season FPL started giving 2 points for defensive contributions
KEEP = 0.97  # how much of a rate is kept per 90 minutes played
FAST, SLOW = 0.8, 0.95  # the same for his minutes, per match, over the last few and over many
NEW_SEASON = {"rates": 0.7, "fast": 0.3, "slow": 0.5}  # how much carries over the summer
SEEDS = 3
TREES = dict(n_estimators=110, learning_rate=0.03, num_leaves=10, min_child_samples=250, reg_lambda=20,
             colsample_bytree=0.5, subsample=0.7, subsample_freq=1, n_jobs=0, verbose=-1)

RATES = ["xg", "xa", "bonus", "saves", "cards", "bps", "dc", "points"]
FORM = ["nineties"] + [f"sum_{r}" for r in RATES] + [
    "dc_nineties", "usual_for", "usual_against", "min_fast", "start_fast", "min_slow", "start_slow", "played_slow",
    "last", "last2", "season_games"]


def prepare(d, odds):
    """Adds what the model needs to match rows from fpl.model.load_past / load_current(blank=False)."""
    from fpl.model import odds_features
    d = d.drop(columns=[c for c in ("odds_team_goals", "odds_opp_goals", "odds_clean_sheet") if c in d]).copy()
    d["was_home"] = d["was_home"].astype(float)
    d = d.reset_index(drop=True)
    match = ["season", "team", "opp", "was_home"]
    known, _ = odds_features(d[match].drop_duplicates().reset_index(drop=True), odds)
    d = d.merge(known, on=match, how="left")
    d["goals_for"], d["goals_against"] = d["odds_team_goals"], d["odds_opp_goals"]
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    for c in ("minutes", "total_points", "goals_scored", "assists", "bonus", "saves", "bps", "yellow_cards", "red_cards"):
        d[c] = num(c)
    d["xg"] = num("expected_goals").fillna(d["goals_scored"] * 0.9)
    d["xa"] = num("expected_assists").fillna(d["assists"] * 0.75)
    d["cards"] = d["yellow_cards"] + 3 * d["red_cards"]
    dc = num("defensive_contribution")
    reached = np.where(d["pos"] == DEF, dc >= 10, (d["pos"] != GK) & (dc >= 12))
    d["dc"] = np.where(d["season"] >= DEFENSIVE_POINTS_FROM, reached * 2.0, 0.0)
    d["points"] = d["total_points"]
    managers = d.drop_duplicates(["season", "GW", "element"]).groupby(["season", "GW"])["selected"].sum() / 15
    managers = pd.MultiIndex.from_frame(d[["season", "GW"]]).map(managers.replace(0, np.nan))
    d["owned"] = num("selected") / np.asarray(managers, dtype=float)
    d["bought"], d["sold"] = (num(c) / (num("selected") + 20000) for c in ("transfers_in", "transfers_out"))
    d["price"] = num("value") / 10
    d["code"] = d["code"].fillna(-d["element"])
    return d


def add_form(d):
    """Each row's form before that gameweek (both matches of a double get the same). Unplayed rows add nothing."""
    d = d.sort_values(["season", "GW", "kickoff_time"]).reset_index(drop=True)
    v = {r: d[r].to_numpy(float) for r in RATES}
    mins, gf, ga = (d[c].to_numpy(float) for c in ("minutes", "goals_for", "goals_against"))
    season, gw = d["season"].to_numpy(), d["GW"].to_numpy()
    counts_dc = season >= DEFENSIVE_POINTS_FROM
    out = np.full((len(d), len(FORM)), np.nan)
    for rows in d.groupby("code", sort=False).indices.values():
        nineties = dc_nineties = w_odds = s_for = s_against = 0.0
        rate = dict.fromkeys(RATES, 0.0)
        fast, slow = np.zeros(3), np.zeros(4)  # [weight, minutes, 60+] and the same plus [played]
        last = last2 = np.nan
        games, now, i = 0, None, 0
        while i < len(rows):
            j = i
            while j < len(rows) and season[rows[j]] == season[rows[i]] and gw[rows[j]] == gw[rows[i]]:
                j += 1
            if season[rows[i]] != now:
                now, games = season[rows[i]], 0
                k = NEW_SEASON["rates"]
                nineties, dc_nineties, w_odds, s_for, s_against = (
                    x * k for x in (nineties, dc_nineties, w_odds, s_for, s_against))
                rate = {r: x * k for r, x in rate.items()}
                fast, slow = fast * NEW_SEASON["fast"], slow * NEW_SEASON["slow"]
            share = lambda a, n: a[n] / a[0] if a[0] else np.nan
            out[rows[i:j]] = [nineties, *rate.values(), dc_nineties, s_for / w_odds if w_odds else np.nan,
                              s_against / w_odds if w_odds else np.nan, share(fast, 1), share(fast, 2), share(slow, 1),
                              share(slow, 2), share(slow, 3), last, last2, games]
            for q in rows[i:j]:
                m = mins[q]
                if np.isnan(m):  # not played yet
                    continue
                keep, full = KEEP ** (m / 90), m / 90
                nineties = nineties * keep + full
                rate = {r: x * keep + v[r][q] for r, x in rate.items()}
                dc_nineties = dc_nineties * keep + full * counts_dc[q]
                if m > 0:
                    w_odds, s_for, s_against = (w_odds * keep + full, s_for * keep + gf[q] * full,
                                                s_against * keep + ga[q] * full)
                fast = fast * FAST + [1, m, m >= 60]
                slow = slow * SLOW + [1, m, m >= 60, m > 0]
                last2, last, games = last, m, games + 1
            i = j
    return pd.concat([d.drop(columns=[c for c in FORM if c in d]), pd.DataFrame(out, columns=FORM)], axis=1)


def minutes_inputs(d, train):
    x = d[["min_fast", "min_slow", "last", "last2"]].fillna(25)
    x["start_fast"], x["start_slow"], x["played_slow"] = (
        d["start_fast"].fillna(0.3), d["start_slow"].fillna(0.3), d["played_slow"].fillna(0.4))
    x["price"], x["season_games"], x["new"] = d["price"], d["season_games"].clip(upper=6), d["min_slow"].isna() * 1.0
    x["favourites"] = d["goals_for"] - d["goals_against"]
    x["owned"] = np.log(d["owned"].fillna(0) + 1e-3)
    first = d["deadline_gw"] == 1  # before GW1 transfers are unlimited and mean nothing, so use a typical week
    for c in ("bought", "sold"):
        x[c] = np.log(d[c] + 0.003)
        x.loc[first, c] = x.loc[train & ~first, c].median()
    x["min_both"] = x["min_fast"] * x["min_slow"] / 90
    x["never_plays"], x["not_lately"] = (x["min_slow"] < 1) * 1.0, (x["min_fast"] < 3) * 1.0
    x["price_new"], x["owned_new"] = x["price"] * x["new"], x["owned"] * x["new"]
    x["sold_sq"], x["sold_starter"] = x["sold"] ** 2, x["sold"] * x["start_slow"]
    return x


def add_parts(d, train):
    """Expected points for each way of scoring. Everything fitted uses the rows in train only."""
    d = d.copy()
    x = minutes_inputs(d, train)
    d["log_owned"], d["log_bought"], d["log_sold"] = x["owned"], x["bought"], x["sold"]
    for pos in (GK, DEF, MID, FWD):
        here, fit = d["pos"] == pos, train & (d["pos"] == pos)
        for c, y in (("p_play", d["minutes"] > 0), ("p_60", d["minutes"] >= 60)):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(x[fit], y[fit])
            d.loc[here, c] = m.predict_proba(x[here])[:, 1]
        d.loc[here, "p_60"] = np.minimum(d.loc[here, "p_60"], d.loc[here, "p_play"])
        on = d[fit & (d["minutes"] >= 1)]
        full = on["minutes"] / 90
        # (rate, full games of "usual for his price" mixed in: more for the noisier ones)
        for c, k in (("xg", 6), ("xa", 6), ("bonus", 12), ("saves", 6), ("cards", 15), ("bps", 8)):
            usual = Ridge(1).fit(on[["price"]], on[c] / full.clip(lower=0.25), sample_weight=full)
            usual = np.clip(usual.predict(d.loc[here, ["price"]]), 0, None)
            d.loc[here, f"rate_{c}"] = (d.loc[here, f"sum_{c}"] + k * usual) / (d.loc[here, "nineties"] + k)
        long, short = (on["minutes"][s].mean() for s in (on["minutes"] >= 60, on["minutes"] < 60))
        d.loc[here, "exp_min"] = d["p_60"][here] * long + (d["p_play"] - d["p_60"])[here] * short
        d.loc[here, "goals_per_xg"] = np.clip(on["goals_scored"].sum() / on["xg"].sum(), 0.7, 1.2)
        d.loc[here, "assists_per_xa"] = on["assists"].sum() / on["xa"].sum()
    full, by_pos = d["exp_min"] / 90, lambda *pts: d["pos"].map(dict(zip((GK, DEF, MID, FWD), pts, strict=True)))
    # how much better this match looks than the ones he made his numbers in
    usual = (d["usual_for"].fillna(1.4) * d["nineties"] + 1.4 * 4) / (d["nineties"] + 4)
    d["match"] = (d["goals_for"] / usual).clip(0.4, 2.5)
    k = np.arange(12)
    lost = (poisson.pmf(k[None], d["goals_against"].to_numpy()[:, None]) * (k // 2)).sum(1)  # -1 per 2 conceded
    clean = by_pos(4, 4, 1, 0)
    d["pts_goals"] = full * d["rate_xg"] * d["match"] * d["goals_per_xg"] * by_pos(6, 6, 5, 4)
    d["pts_assists"] = full * d["rate_xa"] * d["match"] * d["assists_per_xa"] * 3
    d["pts_clean"] = d["p_60"] * np.exp(-d["goals_against"]) * clean
    d["pts_bonus"] = full * d["rate_bonus"] * (0.3 + 0.7 * d["match"])
    saves = np.where(d["pos"] == GK, full * d["rate_saves"] * (0.4 + 0.6 * d["goals_against"] / 1.4) / 3 * 0.85, 0)
    dc_rate = (d["sum_dc"] + 3 * by_pos(0.0, 0.6, 0.5, 0.1)) / (d["dc_nineties"] + 3)
    d["pts_dc"] = np.where(d["season"] >= DEFENSIVE_POINTS_FROM, full * dc_rate, 0.0)
    d["before_dc"] = (d["p_play"] + d["p_60"] + d["pts_goals"] + d["pts_assists"] + d["pts_clean"] + d["pts_bonus"]
                      - np.where(clean == 4, lost * full, 0) + saves - full * d["rate_cards"])
    return d


CORRECTION = ["before_dc", "p_play", "p_60", "exp_min", "pts_goals", "pts_assists", "pts_clean", "pts_bonus", "rate_bps",
              "rate_xg", "rate_xa", "goals_for", "goals_against", "match", "price", "min_fast", "min_slow", "last",
              "start_slow", "nineties", "pos", "points_per_90", "log_owned", "log_bought", "log_sold"]


def predict(played, upcoming):
    """Points for each row of upcoming (one per player and match, in its order).

    played: prepare()d rows of finished matches. upcoming: the same columns where known, with GW the week of the match,
    deadline_gw the week being planned from, and price, owned, bought and sold as they are at that deadline."""
    first = upcoming.sort_values("kickoff_time").drop_duplicates("element")
    ask = first.assign(GW=99, minutes=np.nan)  # one unplayed row per player reads off his form as of now
    d = add_form(pd.concat([played, ask], ignore_index=True))
    form = d[d["GW"] == 99].set_index("element")[FORM]
    ask = upcoming.drop(columns=[c for c in FORM if c in upcoming]).join(form, on="element")
    d = d[d["GW"] != 99]
    return fit_predict(pd.concat([d.assign(deadline_gw=d["GW"]), ask], ignore_index=True), len(d))


def fit_predict(d, n_train):
    """First n_train rows (with their form) train it; returns the points of the rest."""
    train = pd.Series(np.arange(len(d)) < n_train, index=d.index)
    first_season = d["season"] == "2022-23"  # form starts from nothing there, so its first weeks teach it little
    d = add_parts(d, train & ~(first_season & (d["GW"] < 4)))
    d["points_per_90"] = (d["sum_points"] + 6 * 3) / (d["nineties"] + 6)
    fit, ask = train & ~(first_season & (d["GW"] < 6)), ~train
    fix = 0
    for s in range(SEEDS):
        m = lgb.LGBMRegressor(random_state=s, **TREES)
        m.fit(d.loc[fit, CORRECTION], (d["total_points"] - d["dc"])[fit], init_score=d.loc[fit, "before_dc"])
        fix = fix + m.predict(d.loc[ask, CORRECTION]) / SEEDS
    return np.maximum((d["before_dc"] + d["pts_dc"])[ask].to_numpy() + fix, 0)


def live_crowd(upcoming, played, elements, managers):
    """Price, ownership and transfers at the next deadline. Early in the week few transfers have been made, so they are
    scaled up to a usual full week (the model learned from full weeks)."""
    e = pd.DataFrame(elements).set_index("id")
    week = played[played["season"] == played["season"].max()].drop_duplicates(["GW", "element"])
    per_manager = week.groupby("GW")["transfers_in"].sum() / (week.groupby("GW")["selected"].sum() / 15)
    so_far = e["transfers_in_event"].sum() / managers
    scale = max(1.0, per_manager.tail(6).median() / so_far) if so_far > 0 and len(per_manager) else 1.0
    owned = e["selected_by_percent"].astype(float) / 100
    at = lambda s: upcoming["element"].map(s).to_numpy(float)
    return upcoming.assign(price=at(e["now_cost"] / 10), owned=at(owned),
                           bought=at(e["transfers_in_event"] * scale / (owned * managers + 20000)),
                           sold=at(e["transfers_out_event"] * scale / (owned * managers + 20000)))
