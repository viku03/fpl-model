"""Score replay_current.py outputs side by side: python -m experiments.replay_score old.csv new.csv ...

FPL keeps no flag history, so availability at each deadline is rebuilt with hindsight: a game the player missed
injured (blanked by mark_injury_absences with today's flags) is treated as known and predicted 0, for every file."""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.harness import best_xi_points
from fpl import model as M

cur = M.load_current()  # with today's flags: blanked rows = injury absences
real = cur[cur["future"] != True]  # noqa: E712
injured = set(zip(real.element[real.total_points.isna()], real.fixture[real.total_points.isna()], strict=False))


def score(r, mask):
    r = r.copy()
    if mask:
        r.loc[[k in injured for k in zip(r.element, r.fixture, strict=False)], "pred"] = 0.0
    out = []
    for ahead, g in r[r.ahead <= 4].groupby("ahead"):
        reg = g[g.minutes_r3 >= 60]
        top = reg.sort_values("pred", ascending=False).groupby(["t", "GW"]).head(50)
        out.append(dict(ahead=ahead, mae=np.abs(g.pred - g.total_points).mean(), bias=(g.pred - g.total_points).mean(),
                        spearman=spearmanr(g.pred, g.total_points)[0], top50=top.total_points.mean()))
    one = r[r.ahead == 0]
    xi = np.mean([best_xi_points(one[one.t == t]) for t in sorted(one.t.unique())])
    return pd.DataFrame(out).round(3), xi


for path in sys.argv[1:]:
    r = pd.read_csv(path)
    for mask in (True, False):
        tab, xi = score(r, mask)
        print(f"\n{path.split('/')[-1]}  {'with' if mask else 'without'} injury mask   best XI {xi:.1f}/week")
        print(tab.to_string(index=False))
