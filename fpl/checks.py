"""Report helpers: warnings when something it relies on is missing or out of date, and each week's matches."""
import pandas as pd


def matches_without_odds(fixtures, team_names, odds, gw, season):
    """The gameweek's matches with no bookmaker odds, as (home, away). The model estimates those from past odds."""
    from fpl.model import key
    f = pd.DataFrame([(team_names[x["team_h"]], team_names[x["team_a"]]) for x in fixtures if x["event"] == gw],
                     columns=["home", "away"])
    o = odds[odds["season"] == season]
    have = set(zip(o["home"], o["away"], strict=True))
    return [(h, a) for h, a, kh, ka in zip(f["home"], f["away"], key(f["home"]), key(f["away"]), strict=True)
            if (kh, ka) not in have]


def report_warnings(gw, n_matches, no_odds, squad_gw, rivals_gw=None):
    """squad_gw: the gameweek squad.json was made for. rivals_gw: the last week in rivals.json (None = not used)."""
    out = []
    if no_odds:
        which = ("any match" if len(no_odds) == n_matches else
                 f"{len(no_odds)} of {n_matches} matches ({', '.join(f'{h} v {a}' for h, a in no_odds)})")
        out.append(f"**No bookmaker odds yet for {which} in GW{gw}.** Those predictions use estimates from earlier "
                   "odds, so run it again once the odds are out.")
    if squad_gw != gw:
        made = f"made for GW{squad_gw}, not GW{gw}" if squad_gw else "not marked with a gameweek"
        out.append(f"**Your squad may be out of date:** squad.json is {made}. Check the players, bank and free "
                   "transfers before you act on this.")
    if rivals_gw is not None and rivals_gw < gw - 1:
        out.append(f"**Your rivals' teams are out of date:** they are from GW{rivals_gw}, and GW{gw - 1} has been "
                   "played since.")
    return out


def by_week_detail(groups):
    # one row per player and week; a double gameweek lists both matches and both sets of odds
    d = groups.first()
    pct, goals = "{:.0%}".format, "{:.2f}".format
    d["match"] = groups.apply(lambda x: " + ".join(f"{r.opp} ({'H' if r.was_home else 'A'})" for r in x.itertuples()))
    d["opp"] = groups["opp"].agg(" + ".join)
    for c, fmt in (("odds_clean_sheet", pct), ("odds_opp_goals", goals), ("odds_team_goals", goals)):
        d[c] = groups[c].agg(lambda x, fmt=fmt: " / ".join(map(fmt, x)))
    for c in ("euro_prev5", "euro_next5"):
        d[c] = groups[c].max()
    return d
