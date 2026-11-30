"""Tables (csv + LaTeX + Markdown), summary.md and report_data.json for each experiment."""
import json
import os

import numpy as np
import pandas as pd


def md_table(df, floatfmt="{:.3f}"):
    def f(x):
        if isinstance(x, (float, np.floating)):
            return "–" if np.isnan(x) else floatfmt.format(x)
        return str(x)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f(x) for x in r.tolist()) + " |")
    return "\n".join(lines)


def tex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def tex_table(df, caption, label, floatfmt="{:.3f}"):
    def f(x):
        if isinstance(x, (float, np.floating)):
            return "--" if np.isnan(x) else floatfmt.format(x)
        return tex_escape(x)
    cols = " & ".join(rf"\textbf{{{tex_escape(c)}}}" for c in df.columns)
    rows = "\n".join(" & ".join(f(x) for x in r.tolist()) + r" \\" for _, r in df.iterrows())
    return (r"\begin{table}[t]" "\n" r"\centering\small" "\n" rf"\caption{{{tex_escape(caption)}}}\label{{{label}}}" "\n"
            rf"\begin{{tabular}}{{l{'r' * (len(df.columns) - 1)}}}" "\n" r"\toprule" "\n" f"{cols} \\\\\n" r"\midrule" "\n"
            f"{rows}\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")


class Report:
    def __init__(self, d, exp, title):
        self.d, self.exp, self.title = d, exp, title
        self.sections, self.tables, self.figures, self.data = [], {}, {}, {}

    def table(self, df, name, caption, floatfmt="{:.3f}"):
        os.makedirs(os.path.join(self.d, "tables"), exist_ok=True)
        df.to_csv(os.path.join(self.d, "tables", f"{name}.csv"), index=False)
        open(os.path.join(self.d, "tables", f"{name}.tex"), "w").write(
            tex_table(df, caption, f"tab:{self.exp[:4]}_{name}", floatfmt))
        self.tables[name] = {"csv": f"tables/{name}.csv", "tex": f"tables/{name}.tex", "caption": caption}
        self.sections.append(f"**Table `{name}`** — {caption} (`tables/{name}.csv`, `.tex`)\n\n{md_table(df, floatfmt)}\n")

    def text(self, s):
        self.sections.append(s + "\n")

    def figure(self, name):
        f = self.figures.get(name)
        if f:
            self.sections.append(f"![{name}]({f['png']})\n\n*Figure `{name}`* — {f['caption']} "
                                 f"(`{f['pdf']}`, poster: `{f['poster']}`)\n")

    def write(self, extra=None):
        data = dict(self.data, tables=self.tables, figures=self.figures, **(extra or {}))
        json.dump(data, open(os.path.join(self.d, "report_data.json"), "w"), indent=1, default=_json_default)
        body = f"# {self.title}\n\nAuto-generated from `results/`. Numbers are accuracy (%) with 95% intervals " \
               f"from 1,000 video-level bootstrap resamples unless stated.\n\n" + "\n".join(self.sections)
        open(os.path.join(self.d, "summary.md"), "w").write(body)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    return str(o)
