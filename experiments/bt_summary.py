"""Average repeated backtest runs: python -m experiments.bt_summary data/replays/bt_end.log"""
import re
import sys

import pandas as pd

rows = [dict(season=m[1], cfg=m[2].split("#")[0].strip(), total=int(m[3]))
        for m in (re.match(r"(\S+) (.+?)\s+total\s+(\d+)", line) for line in open(sys.argv[1])) if m]
r = pd.DataFrame(rows)
s = r.groupby(["cfg", "season"]).total.agg(["mean", "std", "count"]).round(0).unstack("season")
s["both_mean"] = r.groupby(["cfg", "season"]).total.mean().unstack().sum(axis=1).round(0)
print(s.to_string())
