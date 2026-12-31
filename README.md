# FPL model

[![tests](https://github.com/viku03/fpl-model/actions/workflows/tests.yml/badge.svg)](https://github.com/viku03/fpl-model/actions/workflows/tests.yml)

Predicts Fantasy Premier League points with a LightGBM model and plans transfers, captains and chips for your actual squad.

## Results

![Season replay](docs/backtest.png)

Each past season is replayed week by week with the planner making every decision (transfers, captain, chips, hits), using only what was known before each deadline, and scored on what actually happened. The same planner fed simple "average of the last 6 games" predictions is the baseline:

| Season | Model + planner | Last-6 form + planner | Difference |
|---|---|---|---|
| 2024-25 | **2,103** (55.3 / GW) | 1,797 (47.3 / GW) | **+306** |
| 2025-26 | **2,374** (62.5 / GW) | 1,743 (45.9 / GW) | **+631** |

These totals are from an earlier version, before the crowd transfer features and the higher `hit_bar`.

Part of the baseline's gap is churn: form-based predictions jump around, so it took 51-54 hits a season chasing them versus 7-12 for the model.

Prediction accuracy, walk-forward (each season predicted by a model trained only on earlier ones):

| | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| MAE (points per player-match) | 0.866 | 0.927 | 0.891 |
| Ranking accuracy among regular starters (Spearman) | 0.372 | 0.361 | 0.302 |
| Weekly top-20 picks, actual points per player | 4.80 | 4.74 | 4.49 |
| Same, picking by last-6 average | 4.25 | 4.22 | 3.85 |

So the model's picks score about 0.5-0.6 points more per player per week than picking on recent form. Single matches are mostly luck, which is why a ranking correlation around 0.3 is normal for FPL.

## How it fits together

```mermaid
flowchart LR
    A[Live game data<br/>players, fixtures, history] --> F
    B[Bookmaker odds] --> F
    C[European & cup<br/>fixtures] --> F
    D[Past seasons] --> F
    F[Features<br/>form, xG, team strength,<br/>odds, rest days] --> M[Main model 30%<br/>LightGBM ensemble]
    F --> Q[Simple model 70%<br/>minutes x rates x odds]
    Q --> P
    F --> H[LightGBM<br/>P 10+ points]
    S[Your squad, bank,<br/>transfers, chips] --> P
    R[League rivals'<br/>ownership & gap] --> P
    M --> P[MILP planner<br/>PuLP / CBC, 6 weeks]
    H --> P
    P --> O[Weekly report<br/>deadline, team news,<br/>transfers, captain, chips]
```

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp config.example.json config.json            # then set entry_id and league_id
```

`entry_id` is the number in your FPL points page URL (`fantasy.premierleague.com/entry/<ID>/event/<GW>`), `league_id` the one in your mini-league's URL. Instead of editing the file you can set `FPL_ENTRY_ID` and `FPL_LEAGUE_ID`. `config.json` and `squad.json` are git-ignored.

The model also needs past-season data in `data/` and a `sources.json` saying where to download data from; neither is included in the repo.

## Weekly use

```
./run.sh             # pulls your squad (entry_id in config.json) and plans
./run.sh --manual    # uses squad.json as it is
scripts/run_before_deadline.sh   # waits, then runs 90 min before the deadline (late news + transfers)
.venv/bin/python -m fpl.benchmark  # our predictions vs FPL's own expected points, per finished week
```

The plan prints and is saved to `reports/plan-GW<next gw>-<date>.md`, with a likely range for each week (about 2 weeks in 3 land in it), and with the stats behind every transfer, captain and chip (fixture, bookmaker clean sheet / goal odds, xGI, recent points, minutes and starts). Run it once a gameweek has finished and before you make any transfers (FPL hides upcoming transfers until the deadline). Re-running before the deadline is fine too, e.g. after Friday's press conferences, to pick up injury news.

## Files

| File | What it does |
|---|---|
| `scripts/refresh_data.sh` | Downloads prices, injury flags, fixtures and every player's match history |
| `fpl/cups.py` | Downloads European and domestic cup fixtures for English clubs into `data/cups.csv` (cached by day) |
| `fpl/odds.py` | Downloads market-average match odds and converts them to expected goals for each side in `data/odds_goals.csv` |
| `fpl/model.py` | Trains on 4 past seasons (2022-23 to 2025-26) + this season so far (finished matches only), calibrates the predictions to real points per position and predicts points per player for the next `horizon` gameweeks into `data/predictions.csv`. Prints walk-forward validation each run |
| `fpl/simple.py` | The simple model: points worked out from minutes, scoring rates and odds, blended into every prediction |
| `fpl/checks.py` | Warnings at the top of the report: no odds yet, or an out-of-date squad or rivals |
| `fpl/rivals.py` | Pulls your mini-league rivals' squads and captains, the gap to first and weeks left, and sets how many differentials to allow and how much risk to take (automatic) |
| `fpl/state.py` | Builds `squad.json` from your team ID: 15 players with selling prices, bank, free transfers, chips used |
| `squad.json` | Your current squad. Edit by hand if needed (e.g. transfers you've made before the deadline, which FPL hides until it passes) |
| `config.json` | Your rules and planner settings |
| `fpl/solver.py` | The optimisation: plans the whole horizon at once (transfers, -4 hits, free transfer banking, captain, bench order, chips) and checks every plan against the rules |
| `fpl/planner.py` | Loads your squad and predictions, calls `fpl/solver.py`, writes the report |

## What the model uses

- Each player's last 1, 3 and 6 games and season average for points, minutes, starts, xG, xA, xGI, xGC, bonus, BPS, ICT, defensive contributions, saves, clean sheets, goals and assists
- Last season's per-game numbers (matched by FPL player code), which matter most in the first few weeks
- Team and opponent attack/defence: xG for and against over the last 8 matches
- Bookmaker odds: expected goals for and against and clean sheet chance for each match. Odds usually only exist for the next gameweek, so later matches use the market's own team attack/defence ratings, worked out from the odds of each club's recent matches
- Fixture congestion: rest days, days to the next match, European or cup games in the 5 days before/after, European games in the last 30 days
- Home and away form separately (last 5 home / last 5 away games)
- Home/away, position, price
- Availability: FPL chance of playing for next week, "Expected back" dates for injuries, players who have left get 0

It averages six LightGBM models: a squared-error and a Huber model (less thrown by rare big hauls), each trained with 3 different random seeds. Settings were picked by random search on 2024-25 and confirmed on 2025-26: small, heavily regularised trees, since one match is mostly noise.

The raw trees shrink towards the average (a raw 4.8 actually averaged 5.3), so the final predictions go through a smooth **calibration curve per position**, learned from the walk-forward predictions. It only rescales the numbers; the order of players is unchanged.

### The blend

Every prediction is **70% the simple model** (`fpl/simple.py`) and 30% the main one above. The simple model works points out the way FPL awards them: chance of playing x the player's own rates x how good the match looks in the odds, then a small LightGBM correction. Each run saves both parts in `data/history/`, so they can be compared later.

| Same planner, 62 eight-week starts | Points a week | 2024-25 | 2025-26 |
|---|---|---|---|
| Main model only | 56.1 | | |
| 30% / 50% simple | 57.5 / 57.1 | +2.3 / +2.4 | +0.4 / -0.4 |
| **70% simple (used)** | **58.1** | **+4.6** | **-0.7** |
| 85% / 100% simple | 57.8 / 58.3 | +4.2 / +5.8 | -0.9 / -1.5 |

The gain is likely but not proven: +2.0 a week, 95% range -1.0 to +4.5. The prediction error is lower at every distance in both seasons, and 60-80% was best on 2024-25, 2025-26 and 2026-27. Shares that changed by position or by weeks ahead did no better on a season they hadn't seen. Re-run it with `experiments/exp_blend.py`.

The accuracy table under Results is for the main model alone.

## Mini-league differentials

Your league position only moves on players you own and rivals don't. Each run, `fpl/rivals.py` reads your league (`league_id` in config.json) and the planner:

- counts expected points the same whoever owns a player (on average that's what moves you), but
- gives a starter a bonus of `risk x 10 x P(10+ points) x (1 - 2 x share of rivals owning him)`: positive for players rivals don't have, negative for ones most of them do (the same for captaincy),
- allows at most `max_differentials` players in the squad owned by 0-1 rivals.

**The default is `risk` 0 with 15 differentials, so the planner simply goes for the most points.** A simulation of GW19-38 in a real 8-team league gave the best top 3 chance that way (58.2%, vs 57.2% chasing the next place and 56.7% chasing first).

Set both to `null` under `differentials` to chase instead. Risk is then automatic from the gap to first and the weeks left, but it stays small (0.25 at most): a tie-breaker between near-equal players, slightly protective when you're leading. `experiments/exp_risk.py` replayed 74 past weeks against 7 made-up rivals drawn from real ownership: the old maximum (1.0) gave up about 1 predicted point a week and lowered the chance of catching up, even with 4 weeks left. The automatic cap is 6, because tighter ones cost more (about 2 points a week at 3 differentials). The report's "Mini-league view" lists your differentials, their big-score chance, and popular players you don't own.

The big-score chance comes from a second LightGBM model trained on whether a player scored 10+ (AUC 0.856 vs 0.815 for recent form on 2025-26, predicted rate 1.4% vs 1.7% actual).

## Rules it knows

- 15-man squad, 2/5/5/3, max 3 per club, valid formation, selling price = purchase + half the rise.
- Free transfers: +1 per week, max 5, kept through a wildcard or free hit. Extra transfers cost 4 points.
- Chip windows come from the game data: one wildcard, free hit, bench boost and triple captain for GW1-19 and a fresh set for GW20-38. Unused first-half chips are lost after GW19.
- `banned_teams` (Liverpool) and `min_players_from_team` (1 Man Utd) apply every week, including free hit squads.

## Settings in config.json

- `horizon`: gameweeks to plan ahead (6 is a good balance; predictions get weaker further out).
- `discount`: later weeks count a bit less because predictions are less certain.
- `chip_reserve_points`: how many extra points a chip must earn before the planner uses it now instead of saving it. This only applies while the chip's window lasts beyond the horizon, so near GW19 it drops to 0 and the planner uses up any chips left. Bench boost is 19 because an ordinary week's bench gives about 11-15 points and one built for a big double gameweek about 19.
- `value_of_saved_free_transfer`: credit for ending the horizon with transfers banked.
- `hit_bar`: how many points a hit must look worth before the planner takes it (a hit still costs 4). In 30 fresh 8-week starts on 2024-25 and 2025-26, hits cost 3.7 points a week and earned about 1 back; a bar of 8 with `bench_weight` 0 gained 2.5 a week (`experiments/exp_bench.py`). Past seasons have no injury news here, so it isn't set higher: a hit to replace an injured starter can still be worth it.
- `bench_weight`: value of each squad player's points on top of the XI. 0, because paying for a bench lost points.
- `free_hit_bench_slots`: what each free hit bench place is worth, as a share of the player's points (first, second, third sub, then the keeper). The first sub came on in about half the weeks in a real 8-team league, the second in 10%, the third and the keeper in 1%. Using them on the normal squad lost about 150 points in a 2024-25 replay.
- `end_value_weeks`: the final squad also counts for this many weeks past the plan (at each player's average), so moves that pay off after week 6 aren't invisible.

## Each new season

Add the finished season to `PAST_SEASONS` and set `CURRENT_SEASON` in `fpl/model.py`, and add its data files to `data/`.

## Tests and experiments

Tests run on every push (GitHub Actions); the 8 that need the downloaded `data/` are skipped there and run locally with `test.py`. `tests/test_core.py` covers the rules and maths, `tests/test_solver.py` the optimiser on a made-up league, and `tests/test_regressions.py` has one test per bug found so far. Every new bug fix gets a test there.

```
.venv/bin/python test.py            # every test (~20 s), including a full planner run
.venv/bin/python test.py --quick    # skip the full planner run
.venv/bin/ruff check .               # lint (also runs in CI)
  .venv/bin/python -m experiments.exp_ideas   # re-run any experiment (features cached in data/features.pkl)
```

`experiments/backtest.py` replays a whole past season week by week with the planner making every decision (predictions only use what was known before each deadline) and scores it on what actually happened. That's how the planner settings in config.json were chosen:

```
  .venv/bin/python -m experiments.backtest preds 2025-26 2024-25   # once, ~5 min
  .venv/bin/python -m experiments.backtest run 2025-26,2024-25     # every setting in CONFIGS, ~15 min
.venv/bin/python docs/make_charts.py                                         # rebuild docs/backtest.png
```

`experiments/harness.py` builds every feature once and scores an idea on 2024-25 and 2025-26 with 5 measures, including the actual points of the best XI the model would have picked each week. Gains under ~1.5 on that measure are noise (the same model re-run varies that much).

## Tried and left out (didn't clearly beat the current model in walk-forward tests)

- Separate models per position (as in OpenFPL): worse on every measure, each position has too little data
- CatBoost (worse), XGBoost (equal), random forest and LightGBM + random forest blends (better at the very top on one measure, worse prediction error)
- Weighting hauls (5+) more in training
- 10-game windows, per-90 rates, player expected goals from odds x xG share: no clear gain
- Penalty / corner / free-kick taker flags (prompted by top managers owning Groß at 98%): no gain, set-piece value already shows up in xG and xA
- Counting this season's games more than past seasons: worse when replaying 2024-25 and 2025-26 from GW9

- Correcting players back from injury (their missed games look like benchings): 189 returning regulars in 2024-26 scored 0.02 less than predicted, so there was nothing to correct
- Separate minutes model (P(0 / 1-59 / 60+ minutes) x points for each): predicts who plays very well but the final points were no better and training took twice as long
- Player's share of team xG as a feature
- Weighting recent seasons more
