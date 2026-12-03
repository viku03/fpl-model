"""Curveball: train to rank players within each gameweek and position (LambdaRank) instead of predicting points.

Squad picking only needs the order. Rank scores are mapped back to points with an isotonic fit on the training rows,
so MAE and the planner still work. python -m experiments.exp_rank"""
import lightgbm as lgb
import numpy as np
from sklearn.isotonic import IsotonicRegression

from experiments.replay_lab import load, predictions, score
from fpl import model as M

WEEKS = [2, 5, 8, 11, 13]


class Rank:
    def __init__(self, tr, feats, blend=0.0):
        self.feats, self.blend = feats, blend
        tr = tr.sort_values(["season", "GW", "pos"])
        grp = tr.groupby(["season", "GW", "pos"], sort=False).size().values
        rel = tr["total_points"].clip(0, 30).round().astype(int)
        p = dict(objective="lambdarank", learning_rate=0.03, num_leaves=15, min_child_samples=100, feature_fraction=0.7,
                 bagging_fraction=0.8, bagging_freq=1, label_gain=list(range(31)), lambdarank_truncation_level=30,
                 verbose=-1, num_threads=0)
        self.m = [lgb.train(dict(p, seed=s), lgb.Dataset(tr[feats], rel, group=grp), 500) for s in range(2)]
        s = self.raw(tr)
        self.iso = IsotonicRegression(out_of_bounds="clip").fit(s, tr["total_points"])
        self.base = M.Ensemble(tr, feats) if blend else None

    def raw(self, X):
        return np.mean([m.predict(X[self.feats]) for m in self.m], axis=0)

    def predict(self, X):
        p = self.iso.predict(self.raw(X))
        return (1 - self.blend) * p + self.blend * self.base.predict(X) if self.blend else p


if __name__ == "__main__":
    c = load()
    print("base", score(predictions(c, lambda tr, f: M.Ensemble(tr, f), c["feats"], weeks=WEEKS), "base"), flush=True)
    print("rank", score(predictions(c, lambda tr, f: Rank(tr, f), c["feats"], weeks=WEEKS, calibrate=False), "rank"), flush=True)
    print("rank+reg 50/50", score(predictions(c, lambda tr, f: Rank(tr, f, 0.5), c["feats"], weeks=WEEKS, calibrate=False), "blend"), flush=True)
