"""Score a model idea on this season's GW-by-GW replay (needs data/replays/cache.pkl from replay_cache.py).

    from experiments.replay_lab import load, run, lgbm_default
    c = load(); print(run(c, lgbm_default, c["feats"], label="baseline"))

A model idea is fit(train_df, feats) -> object with .predict(df). Each week t trains on past seasons plus this
season's games before t, predicts GW t..t+4, and is scored against actual points. Injury absences are masked with
hindsight (predicted 0) for every idea alike, since FPL keeps no flag history."""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments.harness import best_xi_points
from fpl import model as M

CALIB = pickle.load(open("data/calibration.pkl", "rb"))
_INJ = None


def load(path="data/replays/cache.pkl"):
    return pickle.load(open(path, "rb"))


def injured():
    global _INJ
    if _INJ is None:
        cur = M.load_current()
        real = cur[cur["future"] != True]  # noqa: E712
        na = real.total_points.isna()
        _INJ = set(zip(real.element[na], real.fixture[na], strict=False))
    return _INJ


def lgbm_default(tr, feats):
    return M.Ensemble(tr, feats)


def predictions(c, fit, feats, weeks=None, ahead=4, calibrate=True, train_filter=None):
    """One row per (t, player, fixture) for GW t..t+ahead with pred and actual."""
    out = []
    for t in weeks or sorted(c["weeks"]):
        w = c["weeks"][t]
        tr = pd.concat([c["past"], w[~w["future"]]], ignore_index=True)
        tr = tr[tr["total_points"].notna()]
        if train_filter is not None:
            tr = train_filter(tr, t)
        model = fit(tr, feats)
        te = w[w["future"] & w["actual"].notna() & (w["GW"] <= t + ahead)].copy()
        p = model.predict(te)
        te["pred"] = M.calibrate(CALIB, p, te["pos"]) if calibrate else p
        te["t"], te["ahead"] = t, te["GW"] - t
        out.append(te)
    r = pd.concat(out, ignore_index=True)
    inj = injured()
    r.loc[[k in inj for k in zip(r.element, r.fixture, strict=False)], "pred"] = 0.0
    return r


def score(r, label=""):
    r = r.rename(columns={"total_points": "_tp"}).assign(total_points=lambda x: x["actual"])
    reg = r[r.minutes_r3 >= 60]
    top = reg[reg.ahead == 0].sort_values("pred", ascending=False).groupby("t").head(50)
    one = r[r.ahead == 0]
    xi = np.mean([best_xi_points(one[one.t == t]) for t in sorted(one.t.unique())])
    # 5-week sum per player from week t: what transfers are judged on
    h = r.groupby(["t", "element"]).agg(p=("pred", "sum"), a=("actual", "sum")).reset_index()
    top5 = h.sort_values("p", ascending=False).groupby("t").head(30).a.mean()
    # are the players it rates highest really that good, or is it picking false highs?
    calls = r[r.pred >= 5]
    truth = dict(top50_pred=round(top.pred.mean(), 3), top50_err=round((top.pred - top.actual).mean(), 3),
                 top50_mae=round(np.abs(top.pred - top.actual).mean(), 3),
                 hit5=round((calls.actual >= 5).mean(), 3) if len(calls) else np.nan, n5=len(calls))
    return dict(label=label, **truth, mae=round(np.abs(r.pred - r.actual).mean(), 4),
                mae0=round(np.abs(one.pred - one.actual).mean(), 4),
                bias=round((r.pred - r.actual).mean(), 3),
                spearman=round(spearmanr(r.pred, r.actual)[0], 4),
                top50=round(top.actual.mean(), 3), top30_5wk=round(top5, 2), best_xi=round(xi, 2))


def run(c, fit, feats, label="", **kw):
    return score(predictions(c, fit, feats, **kw), label)
