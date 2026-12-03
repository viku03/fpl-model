"""Do FPL-Core-Insights stats help? Replay GW1-13 this season: python -m experiments.exp_coreins"""
import sys

import pandas as pd

from experiments import coreins as CI
from experiments.replay_lab import load, predictions, score
from fpl import model as M

c = load()
c["past"], ci = CI.add(c["past"])
c["weeks"] = {t: CI.add(w)[0] for t, w in c["weeks"].items()}
sub = [f for f in ci if any(k in f for k in ("total_shots", "touches_opposition_box", "pen_att", "xgot", "chances_created"))
       and not f.endswith("_r3")]
variants = {"all": c["feats"] + ci, "sub": c["feats"] + sub}
for name in sys.argv[1:] or variants:
    r = predictions(c, lambda tr, f: M.Ensemble(tr, f), variants[name])
    r.to_pickle(f"data/replays/ci_{name}.pkl")
    print(name, score(r, name), flush=True)
print("base", score(pd.read_pickle("data/replays/base_preds.pkl"), "base"))
