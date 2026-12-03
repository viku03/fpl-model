# ruff: noqa: E701, E702  (quick experiment script)
import sys
import numpy as np
import lightgbm as lgb
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from experiments.replay_lab import load, run
from fpl import model as M


class Avg:
    def __init__(s, parts, w=None):
        s.p, s.w = parts, w

    def predict(s, X):
        return np.average([p.predict(X) for p in s.p], axis=0, weights=s.w)


class Wrap:
    def __init__(s, m, f):
        s.m, s.f = m, f

    def predict(s, X):
        return s.m.predict(X[s.f])


def lgbm(params, rounds=600, seeds=3):
    def fit(tr, f):
        y = tr.total_points
        ds = lambda p: lgb.Dataset(tr[f], y.clip(lower=0) if p["objective"] in ("poisson", "tweedie") else y)
        return Avg([Wrap(lgb.train(dict(p, seed=s), ds(p), rounds), f) for s in range(seeds) for p in params])

    return fit


base = lgbm((M.PARAMS, M.HUBER))


def cat(tr, f, loss="RMSE"):
    m = CatBoostRegressor(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=10,
        loss_function=loss,
        verbose=0,
        thread_count=8,
        random_seed=0,
    )
    return Wrap(m.fit(tr[f], tr.total_points), f)


def xgb(tr, f):
    m = XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=200,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=20,
        n_jobs=8,
        tree_method="hist",
    )
    return Wrap(m.fit(tr[f], tr.total_points), f)


def hgb(tr, f):
    m = HistGradientBoostingRegressor(
        max_iter=600, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=20, random_state=0
    )
    return Wrap(m.fit(tr[f], tr.total_points), f)


def ridge(tr, f):
    m = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(10.0))
    return Wrap(m.fit(tr[f].astype(float), tr.total_points), f)


P = M.PARAMS
C = {
    "baseline": base,
    "lgb_5seeds": lgbm((M.PARAMS, M.HUBER), seeds=5),
    "lgb_lr015_1200": lgbm((dict(P, learning_rate=0.015), dict(M.HUBER, learning_rate=0.015)), 1200),
    "lgb_leaves31_mcs100": lgbm((dict(P, num_leaves=31, min_child_samples=100), M.HUBER)),
    "lgb_poisson+huber": lgbm((dict(P, objective="poisson"), M.HUBER)),
    "lgb_tweedie+huber": lgbm((dict(P, objective="tweedie", tweedie_variance_power=1.3), M.HUBER)),
    "lgb_sq+huber+poisson": lgbm((P, M.HUBER, dict(P, objective="poisson"))),
    "catboost": cat,
    "xgb": xgb,
    "hgb": hgb,
    "ridge": ridge,
    "base+cat": lambda tr, f: Avg([base(tr, f), cat(tr, f)]),
    "base+cat+xgb": lambda tr, f: Avg([base(tr, f), cat(tr, f), xgb(tr, f)]),
    "base+ridge_0.8/0.2": lambda tr, f: Avg([base(tr, f), ridge(tr, f)], [0.8, 0.2]),
}
if __name__ == "__main__":
    c = load()
    weeks = None if "full" in sys.argv else [2, 5, 8, 11, 13]
    names = [a for a in sys.argv[1:] if a != "full"] or list(C)
    for n in names:
        try:
            print(run(c, C[n], c["feats"], label=n, weeks=weeks), flush=True)
        except Exception as e:
            print(n, "FAILED", repr(e)[:200], flush=True)
