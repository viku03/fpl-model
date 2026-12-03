"""Does the model lean too much on one big game, price or last season? Try outlier-proof form features."""
import sys

import numpy as np

from experiments.harness import Model, evaluate, load

d, feats, _ = load()
feats = [c for c in d.columns if c in set(feats)]


def past_median(col, w=6):
    # same rules as model.rolling_features: earlier games only, future weeks get the latest value
    real = d[~d["future"]].sort_values(["season", "element", "kickoff_time"])
    after = real.groupby(["season", "element"])[col].rolling(w, min_periods=1).median()
    after = after.reset_index(level=[0, 1], drop=True).reindex(real.index)
    out = after.groupby([real.season, real.element]).shift(1).reindex(d.index)
    last = after.groupby([real.season, real.element]).last()
    fut = d["future"]
    out[fut] = [last.get((s, e), np.nan) for s, e in zip(d.season[fut], d.element[fut], strict=False)]
    return out


d["total_points_med6"] = past_median("total_points")
d["expected_goal_involvements_med6"] = past_median("expected_goal_involvements")
d["points_trend"] = d["total_points_r6"] - d["total_points_std"]
d["xgi_trend"] = d["expected_goal_involvements_r6"] - d["expected_goal_involvements_std"]
robust = ["total_points_med6", "expected_goal_involvements_med6", "points_trend", "xgi_trend"]
prior = [c for c in feats if c.startswith("prior_")]

variants = {
    "current": feats,
    "+ medians and trends": feats + robust,
    "no price": [c for c in feats if c != "value"],
    "no last season": [c for c in feats if c not in prior],
    "+ robust, no price": [c for c in feats if c != "value"] + robust,
}
pick = sys.argv[1:] or list(variants)
for name in pick:
    evaluate(d, variants[name], lambda tr, f: Model(tr, f, seeds=2), label=name)
    print(flush=True)
