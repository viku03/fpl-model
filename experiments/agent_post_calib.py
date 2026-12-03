# ruff: noqa: E701, E702  (quick experiment script)
import numpy as np
import pandas as pd
from experiments.replay_lab import score

d = pd.read_pickle("data/replays/base_preds.pkl")


def S(lbl, p):
    r = d.assign(pred=p)
    s = score(r, lbl)
    print(s)


app = np.where(d.minutes_r6.fillna(0) >= 60, 2, np.where(d.minutes_r6.fillna(0) > 0, 1, 0))
xgf = (
    d.exp_attack_points.fillna(0)
    + d.exp_cs_points.fillna(0)
    + app * (d.minutes_r6.fillna(0) / 90).clip(0, 1)
    + d.bonus_r6.fillna(0)
)
base = {
    "model": d.pred,
    "r6": d.total_points_r6.fillna(0),
    "r10": d.total_points_r10.fillna(d.total_points_r6).fillna(0),
    "xgform": xgf,
}
for k, v in base.items():
    S(k, v)
for w in [0.1, 0.2, 0.3]:
    S(f"blend r10 {w}", (1 - w) * d.pred + w * base["r10"])
    S(f"blend xg {w}", (1 - w) * d.pred + w * xgf)
pm = d.groupby(["t", "pos"]).pred.transform("mean")
for a in [0.05, 0.1]:
    S(f"shrink {a}", (1 - a) * d.pred + a * pm)
for a in [0.03, 0.06]:
    S(f"decay ahead {a}", d.pred * (1 - a * d.ahead) + a * d.ahead * pm)
for s in [1.05, 1.1]:
    S(f"stretch {s}", pm + (d.pred - pm) * s)
# error analysis + OOS correction by pos x price band
d["band"] = pd.cut(d.value, [0, 50, 65, 85, 200], labels=["<5", "5-6.5", "6.5-8.5", "8.5+"])
d["err"] = d.pred - d.actual
print(d.groupby(["pos", "band"], observed=True).err.agg(["mean", "count"]).round(2))
print(d.groupby("ahead").err.mean().round(3))
tr = d.t <= 7
corr = d[tr].groupby(["pos", "band"], observed=True).err.mean()
c = d.set_index(["pos", "band"]).index.map(lambda k: corr.get(k, 0)).values
for f in [0.5, 1]:
    p = d.pred - f * c
    te = d.t >= 8
    print("OOS", f, score(d[te].assign(pred=p[te]), "corr"), score(d[te], "base"))
