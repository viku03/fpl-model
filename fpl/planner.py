"""Plan transfers, captain and chips for the squad in squad.json and write the weekly report."""
import json
import os

import pandas as pd

from fpl import team_news
from fpl.checks import by_week_detail, matches_without_odds, report_warnings
from fpl.model import CURRENT_SEASON, one_match_ban
from fpl.settings import load_config
from fpl.solver import CHIPS, chip_windows, check_week, likely_range, solve

cfg = load_config()
state = json.load(open("squad.json"))
boot = json.load(open("data/boot.json"))
pred = pd.read_csv("data/predictions.csv", index_col=0)

team = {t["id"]: t["short_name"] for t in boot["teams"]}
els = {e["id"]: e for e in boot["elements"]}
GWS = [int(c[2:]) for c in pred.columns]
g0 = GWS[0]
owned = {p["id"]: p["sell"] for p in state["squad"]}
assert len(owned) == 15, "squad.json must list 15 players"

players = pd.DataFrame([dict(id=e["id"], pos=e["element_type"], club=team[e["team"]], price=e["now_cost"] / 10)
                        for e in boot["elements"]
                        if e["status"] not in ("u", "n") or e["id"] in owned or one_match_ban(e)]).set_index("id")
windows = chip_windows(boot["chips"], state["chips_used"], g0)
active = {u["name"] for u in state["chips_used"] if u["gw"] == g0}

# config "keep": names of players never to sell (e.g. ["Raya"])
by_name = {els[i]["web_name"]: i for i in owned}
cfg["keep"] = [by_name[n] for n in cfg.get("keep", []) if n in by_name]
cfg["sell"] = [by_name[n] for n in cfg.get("sell", []) if n in by_name]  # config "sell": e.g. ["Lammens"]
# mini-league differentials (rivals.py): automatic from the gap and weeks left unless overridden
haul = pd.read_csv("data/predictions_haul.csv", index_col=0) if os.path.exists("data/predictions_haul.csv") else None
rivals = None
dcfg = cfg.get("differentials", {})
if os.path.exists("data/rivals.json") and dcfg.get("auto", True) is not False:
    rv = json.load(open("data/rivals.json"))
    rivals = dict(ownership={int(k): v for k, v in rv["ownership"].items()},
                  captaincy={int(k): v for k, v in rv["captaincy"].items()},
                  risk=dcfg.get("risk") if dcfg.get("risk") is not None else rv["risk"],
                  max_differentials=dcfg.get("max_differentials") or rv["max_differentials"],
                  owned_by_at_most=dcfg.get("owned_by_at_most", 1) / max(rv["rivals"], 1), info=rv)
plan = solve(pred, players, owned, state["bank"], state["free_transfers"], windows, cfg, active,
             haul=haul, rivals=rivals)
print("Solver status:", plan.status)
for w in plan.weeks:
    problems = check_week(w, players, cfg)
    if problems:
        raise SystemExit(f"Plan for GW{w.gw} breaks the rules: {', '.join(problems)}")

# the best plan that does something else this week: shows when a decision is close to a coin flip
runner_up = None
first_move = (plan.weeks[0].chip, set(plan.weeks[0].ins))
try:
    runner_up = solve(pred, players, owned, state["bank"], state["free_transfers"], windows, cfg, active,
                      haul=haul, rivals=rivals, avoid=first_move)
except RuntimeError:  # nothing else is legal (e.g. the chip is already played)
    pass

POS_NAME = "GKP DEF MID FWD".split()
CHIP_NAME = {"wildcard": "Wildcard", "freehit": "Free hit", "bboost": "Bench boost", "3xc": "Triple captain"}
pos, club, buy = players["pos"], players["club"], players["price"]
pts = lambda i, g: float(pred.at[i, f"gw{g}"]) if i in pred.index else 0.0
# from the transfer's week to the end: weeks before he arrives don't count (a GW16 buy showed -1.2 from GW14-15)
horizon_pts = lambda i, frm: sum(pts(i, g) for g in GWS if g >= frm)
name = lambda i: els[i]["web_name"]

try:
    detail = pd.read_csv("data/predictions_detail.csv").groupby(["element", "GW"])
    detail = by_week_detail(detail)
except FileNotFoundError:
    detail = None


def why(i, g):
    label = f"{name(i)} ({club[i]}, £{buy[i]}m)"
    if detail is None or (i, g) not in detail.index:
        return f"{label}: {pts(i, g):.1f} pts predicted"
    r = detail.loc[(i, g)]
    form = (f"last 6: {r.total_points_r6:.1f} pts/game, {r.minutes_r6:.0f} mins, "
            f"{r.starts_r6 * 6:.0f}/6 starts") if pd.notna(r.total_points_r6) else "no recent games"
    if pos[i] <= 2:
        role = f"clean sheet chance {r.odds_clean_sheet}, opponent expected goals {r.odds_opp_goals}"
    else:
        role = f"xGI {r.expected_goal_involvements_r6:.2f}/game, team expected goals {r.odds_team_goals}"
    euro = " · European game within 5 days" if (r.euro_prev5 or r.euro_next5) else ""
    return f"{label} vs {r.match}: **{pts(i, g):.1f} pts** · {role} · {form}{euro}"


chips_left = [CHIP_NAME[k] for k in CHIPS if any(a <= g0 <= b for a, b in windows.get(k, []))]
# deadlines in Dublin / UK time (handles GMT vs BST automatically)
dublin = {e["id"]: pd.Timestamp(e["deadline_time"]).tz_convert("Europe/Dublin") for e in boot["events"]}
lines = [f"# ⏰ GW{g0} DEADLINE: {dublin[g0]:%A %d %B, %H:%M} (Dublin / UK time)", "",
         "Make transfers and set your team before this. Later deadlines: "
         + " · ".join(f"GW{g} {dublin[g]:%a %d %b %H:%M}" for g in GWS[1:]), "",
         f"## FPL plan: GW{GWS[0]}-{GWS[-1]}", "",
         f"Made {pd.Timestamp.now(tz='Europe/Dublin'):%a %d %b %H:%M}. "
         f"Bank £{state['bank']}m, {state['free_transfers']} free transfers, "
         f"chips left this half: {', '.join(chips_left) or 'none'}.",
         "", "Only act on the first gameweek. Run it again after each gameweek, since everything later will change.", ""]

fixtures = json.load(open("data/fix.json"))
odds = (pd.read_csv("data/odds_goals.csv") if os.path.exists("data/odds_goals.csv")
        else pd.DataFrame(columns=["season", "home", "away"]))
warnings = report_warnings(
    g0, sum(f["event"] == g0 for f in fixtures),
    matches_without_odds(fixtures, {t["id"]: t["name"] for t in boot["teams"]}, odds, g0, CURRENT_SEASON),
    state.get("next_gw"), rivals["info"]["gameweek"] if rivals else None)
if warnings:
    lines += ["## ⚠️ Check before you act", ""] + [f"- {w}" for w in warnings] + [""]

# team news
clubs = team_news.club_status(boot, fixtures, g0)
now = pd.Timestamp.now(tz="Europe/Dublin")
for c in clubs.values():
    c["state"] = team_news.news_state(c, dublin[g0], now)
first = plan.weeks[0]
full_name = {t["short_name"]: t["name"] for t in boot["teams"]}
lines += ["## 📰 Team news check", "",
          f"FPL updates injury flags after each club's press conference. Your GW{g0} players "
          "(starting XI, bench, and anyone coming in):", ""]
for i in first.xi + first.bench:
    tag = " (new signing)" if i in first.ins else ""
    lines.append("- " + team_news.player_line(els[i], full_name[club[i]], clubs) + tag)
waiting = sorted({full_name[club[i]] for i in first.xi + first.bench
                  if clubs[full_name[club[i]]]["state"][0] in ("⏳", "⌛")})
lines += ["", ("**Still waiting on:** " + "; ".join(f"{n} ({clubs[n]['state'][1]})" for n in waiting)
               + ". Run it again after the ones marked ⏳ if you can.")
          if waiting else "**All your clubs' news is in.**", "",
          "FPL only timestamps a club when a flag changes, so once the usual time has passed with no update, "
          "it's read as no changes.", "",
          "<details><summary>Every club</summary>", "",
          "| Club | Kicks off | FPL news last updated | This week's news in? | Flagged players |", "|---|---|---|---|---|"]
for club_name, c in sorted(clubs.items(), key=lambda kv: kv[1]["kickoff"] or pd.Timestamp.max.tz_localize("UTC")):
    ko = f"{c['kickoff'].tz_convert('Europe/Dublin'):%a %H:%M}" if c["kickoff"] is not None else "no match"
    upd = f"{c['last_update'].tz_convert('Europe/Dublin'):%a %d %b %H:%M}" if c["last_update"] is not None else "-"
    state_txt = " ".join(c["state"])
    lines.append(f"| {club_name} | {ko} | {upd} | {state_txt} | {c['flagged']} |")
lines += ["", "</details>", ""]

CLOSE = 2.0  # points over the whole plan: smaller than the plan's own error


def move(w):
    ins, outs = ", ".join(name(i) for i in w.ins), ", ".join(name(i) for i in w.outs)
    moves = f"{outs} → {ins}" if w.ins else "no transfers"
    if w.chip:
        moves = CHIP_NAME[w.chip].lower() + ("" if w.chip == "freehit" else f", {moves}")
    return moves + (f" (-{cfg['hit_cost'] * w.hits})" if w.hits else "")


if runner_up:
    behind = plan.value - runner_up.value
    verdict = ("**Close call:** either is fine, so late news or your own view can decide it." if behind < CLOSE
               else "**Clear choice.**")
    if "Optimal" not in (plan.status, runner_up.status) or plan.status != runner_up.status:
        verdict += " (The planner ran out of time on one of them, so the gap is approximate.)"
    later = [f"{CHIP_NAME[w.chip].lower()} in GW{w.gw}" for w in runner_up.weeks[1:] if w.chip]
    lines += ["## ⚖️ How close is this week's decision?", "",
              f"- **Best:** {move(first)}",
              f"- **Runner-up:** {move(runner_up.weeks[0])}" + (f", then {', '.join(later)}" if later else ""),
              f"- The runner-up is worth **{max(behind, 0):.1f} points less** over GW{GWS[0]}-{GWS[-1]}. {verdict}", ""]

if rivals:
    rv = rivals["info"]
    rown = rivals["ownership"]
    hp = lambda i: float(haul.at[i, f"gw{g0}"]) if haul is not None and i in haul.index else 0.0
    setting = ("Setting: **most points**, with no chasing or protecting." if rivals["risk"] == 0 else
               f"Setting: up to **{rivals['max_differentials']} differentials** in your squad, risk "
               f"**{rivals['risk']}** (above 0 favours players rivals don't have, below 0 protects a lead).")
    lines += ["## 🎯 Mini-league view", "",
              f"You're **{rv['gap']} pts behind first** with **{rv['weeks_left']} gameweeks left** "
              f"(~{rv['gap'] / max(rv['weeks_left'], 1):.1f} a week to make up). {setting}", "",
              "Your league position only moves on players you own and rivals don't. Expected points count the same "
              "either way; a differential adds the chance of a big week your rivals don't get.",
              "Shares are weighted: rivals with no transfers in 4 weeks count 0, an active leader out of reach "
              "counts half, everyone else fully.", ""]
    diffs = [i for i in first.xi if rown.get(i, 0) <= rivals["owned_by_at_most"] + 1e-9]
    if diffs:
        lines += ["**Your differentials this week:**", ""] + [
            f"- {name(i)} ({club[i]}): owned by {rown.get(i, 0):.0%} of active rivals · "
            f"{pts(i, g0):.1f} pts predicted · {hp(i):.0%} chance of 10+" for i in diffs] + [""]
    template = sorted((int(i) for i, o in rown.items() if o >= 0.5 and int(i) not in first.squad and int(i) in els),
                      key=lambda i: -pts(i, g0))
    if template:
        lines += ["**Popular with rivals, not in your team** (if they haul, rivals gain on you):", ""] + [
            f"- {name(i)}: owned by {rown[i]:.0%} of active rivals · {pts(i, g0):.1f} pts predicted · "
            f"{hp(i):.0%} chance of 10+" for i in template[:6]] + [""]
    if rv.get("teams"):
        lines += [f"**Chips your rivals can still play from GW{g0}:**", ""] + [
            f"- {t['name']} ({t['total'] - rv['my_total']:+d} pts vs you): "
            f"{', '.join(CHIP_NAME.get(c, c).lower() for c in t['chips']) or 'none'}" for t in rv["teams"]] + [""]
    capped = rivals["captaincy"].get(first.captain, 0)
    lines += [f"Captain {name(first.captain)} is captained by {capped:.0%} of active rivals.", ""]

for w in plan.weeks:
    g = w.gw
    free_used = 0 if w.chip in ("wildcard", "freehit") else len(w.ins) - w.hits
    low, high = likely_range(w, lambda i, g=g: pts(i, g))
    lines += [f"## GW{g}: {w.points:.1f} predicted points", "",
              f"Likely range: **{low:.0f}-{high:.0f}**" + (" (about 2 weeks in 3 land in it, so a score near either "
                                                         "end is normal)" if g == g0 else ""), "",
              f"Chip: **{CHIP_NAME[w.chip] if w.chip else 'none'}** · **{len(w.ins)} transfer(s)** · "
              f"free transfers: using {free_used} of {w.free_transfers}, saving {w.free_transfers - free_used} · "
              f"hits {w.hits} (-{cfg['hit_cost'] * w.hits}) · bank after £{w.bank:.1f}m", ""]
    if w.ins:
        lines += ["### Transfers", ""]
        moved = [name(i) for i in w.outs if club[i] in cfg["banned_teams"]]
        if moved:
            lines += [f"{', '.join(moved)} must go: he now plays for a club you never pick.", ""]
        for o, n in zip(sorted(w.outs, key=lambda i: pos[i]), sorted(w.ins, key=lambda i: pos[i]), strict=False):
            lines += [f"- **OUT** {why(o, g)}", f"- **IN** {why(n, g)}",
                      f"  - Over GW{g}-{GWS[-1]}: {horizon_pts(n, g):.1f} vs {horizon_pts(o, g):.1f} predicted pts "
                      f"({horizon_pts(n, g) - horizon_pts(o, g):+.1f})", ""]
    elif w.chip == "freehit":
        fh_in = sorted(set(w.playing) - set(w.squad), key=lambda i: pos[i])
        fh_out = sorted(set(w.squad) - set(w.playing), key=lambda i: pos[i])
        lines += ["### Free hit squad (this week only, your squad comes back next week)", ""]
        lines += [f"- **OUT** {name(o)} ({club[o]}) · **IN** {why(n, g)}" for o, n in zip(fh_out, fh_in, strict=False)]
        lines += [""]
    else:
        lines += ["No transfers: none of the options gain enough to beat saving the transfer.", ""]

    if w.chip == "bboost":
        bench_pts = sum(pts(i, g) for i in w.bench)
        lines += [f"**Why bench boost now:** the bench is predicted {bench_pts:.1f} pts this week.", ""]
    elif w.chip == "3xc":
        lines += [f"**Why triple captain now:** {name(w.captain)} is predicted {pts(w.captain, g):.1f} pts, "
                  f"so the chip adds about {pts(w.captain, g):.1f}.", ""]
    elif w.chip == "freehit":
        lines += ["**Why free hit now:** this week's best squad beats yours by enough to be worth the chip.", ""]
    elif w.chip == "wildcard":
        lines += ["**Why wildcard now:** rebuilding the squad beats using free transfers by enough "
                  "to be worth the chip.", ""]

    lines += ["### Team", "", "| Pos | Player | Club | vs | Pts |", "|---|---|---|---|---|"]
    for i in sorted(w.xi, key=lambda i: (pos[i], -pts(i, g))):
        tag = " **(C)**" if i == w.captain else " (V)" if i == w.vice else ""
        opp = detail.loc[(i, g)].opp if detail is not None and (i, g) in detail.index else "-"
        lines.append(f"| {POS_NAME[pos[i] - 1]} | {name(i)}{tag} | {club[i]} | {opp} | {pts(i, g):.1f} |")
    lines += ["", "Bench (in order): " + ", ".join(f"{name(i)} {pts(i, g):.1f}" for i in w.bench), "",
              f"**Captain:** {why(w.captain, g)}", ""]
    top = [i for i in sorted(w.xi, key=lambda i: -pts(i, g)) if i != w.captain][:2]
    if top and pts(top[0], g) > pts(w.captain, g):
        lines += [f"{name(w.captain)} is captained over {name(top[0])} ({pts(top[0], g):.1f}, higher prediction) "
                  "because fewer rivals own or captain him, so his big-score chance gains you ground "
                  "(mini-league setting).", ""]
    if g == g0:
        lines += ["Next best captains: " + ", ".join(f"{name(i)} {pts(i, g):.1f}" for i in top), "",
                  "### Why each starter", ""]
        lines += [f"- {why(i, g)}" for i in sorted(w.xi, key=lambda i: (pos[i], -pts(i, g)))] + [""]

total = sum(w.points for w in plan.weeks)
lines += [f"**Total predicted over GW{GWS[0]}-{GWS[-1]}: {total:.1f}**", "",
          "Chips not used in this plan are being saved: the planner only uses one early when it beats the "
          "`chip_reserve_points` in config.json. Once a chip's last week is inside the plan, that bar is 0 and "
          "the chip goes in the week where it gains most."]
report = "\n".join(lines)
# tests set FPL_REPORT_DIR so they never overwrite your report
out = os.path.join(os.environ.get("FPL_REPORT_DIR", "reports"), f"plan-GW{g0}-{pd.Timestamp.now():%Y-%m-%d}.md")
open(out, "w").write(report)
print(report)
print(f"\nSaved {out}")
