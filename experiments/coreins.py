"""Per-match Opta-style player stats from FPL-Core-Insights (github.com/olbauday/FPL-Core-Insights, 2024-25 on).

Files are downloaded to data/coreins/ (same folder layout as the repo). player_id there is the FPL element id.
add(d) adds rolling per-appearance averages (last 3, last 6, season) with the prefix ci_; seasons before 2024-25 get NaN."""
import glob

import pandas as pd

from fpl import model as M

COLS = ["total_shots", "shots_on_target", "xgot", "touches_opposition_box", "chances_created", "big_chances_missed",
        "pen_att", "accurate_crosses", "successful_dribbles", "touches"]
_RAW = None


def raw():
    global _RAW
    if _RAW is None:
        out = []
        for s in ("2024-2025", "2025-2026", "2026-2027"):
            for f in glob.glob(f"data/coreins/{s}/**/GW*/playermatchstats.csv", recursive=True):
                x = pd.read_csv(f)
                x = x[x.match_id.str.contains("-prem-")]
                x["GW"] = int(f.split("/GW")[1].split("/")[0])
                x["season"] = s[:5] + s[-2:]
                out.append(x)
        r = pd.concat(out, ignore_index=True)
        r["pen_att"] = r["penalties_scored"].fillna(0) + r["penalties_missed"].fillna(0)
        r = r.rename(columns={"player_id": "element"})
        _RAW = r.groupby(["season", "element", "GW"], as_index=False)[COLS].sum()
    return _RAW


def add(d, windows=(3, 6, 0), cols=COLS):
    d = d.drop(columns=[c for c in d.columns if c.startswith("ci_")])
    keep = d.index
    d = d.merge(raw()[["season", "element", "GW"] + list(cols)], on=["season", "element", "GW"], how="left")
    d.index = keep
    d, feats = M.rolling_features(d, ["season", "element"], list(cols), windows, prefix="ci_")
    return d.drop(columns=list(cols)), feats
