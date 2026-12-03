"""Core-Insights features on last season (2025-26; trained on 2022-25, of which 2024-25 has the stats)."""
from experiments import coreins as CI
from experiments.harness import evaluate, load
from fpl import model as M

d, F, _ = load()
d, ci = CI.add(d)
sub = [f for f in ci if any(k in f for k in ("total_shots", "touches_opposition_box", "pen_att", "xgot", "chances_created"))
       and not f.endswith("_r3")]
m = lambda tr, f: M.Ensemble(tr, f)
for name, f in (("base", F), ("all", F + ci), ("sub", F + sub)):
    r = evaluate(d, f, m, label=name, seasons=("2025-26",))
