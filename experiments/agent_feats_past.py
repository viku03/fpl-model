# ruff: noqa: E701, E702  (quick experiment script)
import sys
from experiments.harness import load, evaluate
from fpl import model as M

d, F, X = load()
results_cols = [
    f for f in F if f.startswith(("total_points_r", "total_points_std", "goals_scored_", "assists_", "venue_total"))
]
sub = [x for x in X if x.startswith("exp_") or "p90" in x]
plain = lambda tr, f: M.Ensemble(tr, f)
V = {
    "base": (plain, F),
    "extra_all": (plain, F + X),
    "extra_sub": (plain, F + sub),
    "no_value": (plain, [f for f in F if f != "value"]),
    "no_prior": (plain, [f for f in F if not f.startswith("prior_")]),
    "no_venue": (plain, [f for f in F if not f.startswith("venue_")]),
    "no_results": (plain, [f for f in F if f not in results_cols]),
    "no_results+sub": (plain, [f for f in F if f not in results_cols] + sub),
    "drop2223": (lambda tr, f: M.Ensemble(tr[tr.season != "2022-23"], f), F),
    "recency_w": (
        lambda tr, f: M.Ensemble(
            tr, f, (1 + 0.25 * (tr.season.str[:4].astype(int) - tr.season.str[:4].astype(int).max())).clip(0.25).values
        ),
        F,
    ),
}
for k in sys.argv[1].split(","):
    m, f = V[k]
    r = evaluate(d, f, m, label=k)
    print(k, "mean", r[["mae", "spearman", "top50", "bestxi"]].mean().round(4).to_dict(), flush=True)
