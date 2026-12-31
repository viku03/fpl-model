"""Bookmaker match odds (free public CSVs), converted to expected goals per team."""
import os
import urllib.request

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from fpl.sources import sources

SEASONS = {"2022-23": "2223", "2023-24": "2324", "2024-25": "2425", "2025-26": "2526", "2026-27": "2627"}
CURRENT = "2026-27"
GOALS = np.arange(11)


def download(url, path, keep_rows=False):
    """Replace the saved file only with a complete one: a cut-off download or an error page must not wipe good odds.
    keep_rows: a season's results only ever grow, so fewer matches than before means the download is broken."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    part = path + ".part"
    try:
        with open(part, "wb") as f:
            f.write(urllib.request.urlopen(req, timeout=30).read())
        try:
            new = pd.read_csv(part, encoding="utf-8-sig")
        except ValueError as e:  # not a CSV, or empty
            raise ValueError(f"{url}: not a usable odds file") from e
        if not {"Div", "HomeTeam", "AwayTeam", "AvgH"} <= set(new.columns):
            raise ValueError(f"{url}: not a usable odds file")
        if keep_rows and os.path.exists(path) and len(new) < len(pd.read_csv(path, encoding="utf-8-sig")):
            raise ValueError(f"{url}: fewer matches than the saved copy")
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def goal_rates(p_home, p_away, p_over):
    def loss(lam):
        h, a = poisson.pmf(GOALS, lam[0]), poisson.pmf(GOALS, lam[1])
        grid = np.outer(h, a)
        ph, pa = np.tril(grid, -1).sum(), np.triu(grid, 1).sum()
        tot = np.add.outer(GOALS, GOALS)
        po = grid[tot > 2].sum()
        return (ph - p_home) ** 2 + (pa - p_away) ** 2 + (po - p_over) ** 2
    return minimize(loss, [1.4, 1.1], bounds=[(0.05, 5), (0.05, 5)], method="L-BFGS-B").x


def main(refresh_past=False):
    frames = []
    for season, code in SEASONS.items():
        path = f"data/odds_{code}.csv"
        if season == CURRENT or refresh_past or not os.path.exists(path):
            download(sources()["odds_season_url"].format(code=code), path, keep_rows=True)
        frames.append(pd.read_csv(path, encoding="utf-8-sig").assign(season=season))
    download(sources()["odds_upcoming_url"], "data/odds_fixtures.csv")
    up = pd.read_csv("data/odds_fixtures.csv", encoding="utf-8-sig")
    frames.append(up[up["Div"] == "E0"].assign(season=CURRENT))
    d = pd.concat(frames, ignore_index=True).dropna(subset=["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"])
    d = d.drop_duplicates(["season", "HomeTeam", "AwayTeam"], keep="last")

    inv = 1 / d[["AvgH", "AvgD", "AvgA"]].values
    p1x2 = inv / inv.sum(axis=1, keepdims=True)
    ou = 1 / d[["Avg>2.5", "Avg<2.5"]].values
    p_over = ou[:, 0] / ou.sum(axis=1)
    lam = np.array([goal_rates(h, a, o) for (h, _, a), o in zip(p1x2, p_over, strict=False)])
    out = pd.DataFrame({"season": d["season"].values, "home": d["HomeTeam"].values, "away": d["AwayTeam"].values,
                        "home_goals": lam[:, 0].round(3), "away_goals": lam[:, 1].round(3)})
    out.to_csv("data/odds_goals.csv", index=False)
    print(f"Saved data/odds_goals.csv: {len(out)} matches with odds")


if __name__ == "__main__":
    main()
