"""Pick the blend weight alpha on the dev split only (accuracy, ties -> mean margin)."""
import os

import pandas as pd

ev = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "eval.csv"))
d = ev[(ev.split == "dev") & (ev.k == 16) & ev.method.str.match(r"^blend_a[0-9.]+$")]
g = d.groupby("method").agg(acc=("correct", "mean"), margin=("margin", "mean"), n=("correct", "size"))
g = g.sort_values(["acc", "margin"], ascending=False)
print(g.to_string(), file=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "alpha_dev.txt"), "w"))
print(g.index[0][len("blend_a"):])
