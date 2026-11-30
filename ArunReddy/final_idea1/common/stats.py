"""Statistics shared by the analyses (team protocol: 1,000 video-level bootstrap resamples, seed 0)."""
import numpy as np
import pandas as pd
from scipy.stats import binomtest

N_BOOT, SEED = 1000, 0


def video_bootstrap(values, videos, n=N_BOOT, seed=SEED):
    """95% interval of the per-question mean when whole videos are resampled."""
    df = pd.DataFrame({"v": np.asarray(values, float), "g": np.asarray(videos)})
    g = df.groupby("g")["v"].agg(["sum", "count"])
    sums, counts = g["sum"].to_numpy(), g["count"].to_numpy()
    if len(sums) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(n, len(sums)))
    res = sums[picks].sum(1) / counts[picks].sum(1)
    return float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))


def mean_ci(values, videos):
    values = np.asarray(values, float)
    lo, hi = video_bootstrap(values, videos)
    return float(values.mean()) if len(values) else np.nan, lo, hi


def wide(df, value, conditions=None):
    """question x condition table of `value` (only questions present in every listed condition)."""
    t = df.pivot_table(index=["qid", "video"], columns="condition", values=value, aggfunc="first")
    if conditions is not None:
        t = t[[c for c in conditions if c in t.columns]]
    return t.dropna()


def paired(df, a, b, value="correct"):
    """mean(a - b) with a video-bootstrap CI on the questions both conditions answered."""
    if a == b:
        return dict(diff=0.0, lo=0.0, hi=0.0, n=int(df[df.condition == a].qid.nunique()))
    t = wide(df, value, [a, b])
    if a not in t or b not in t or len(t) == 0:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, n=0)
    d = t[a].astype(float) - t[b].astype(float)
    m, lo, hi = mean_ci(d.to_numpy(), t.index.get_level_values("video"))
    return dict(diff=m, lo=lo, hi=hi, n=len(t))


def mcnemar(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return float(p), n01, n10


def auroc(score, positive):
    """Mann-Whitney AUROC; nan if a class is empty."""
    from scipy.stats import rankdata
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    n1, n0 = positive.sum(), (~positive).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def clustered_ols(y, X, groups):
    """OLS with standard errors clustered by group. Returns a coefficient table."""
    import statsmodels.api as sm
    X = sm.add_constant(X, has_constant="add")
    fit = sm.OLS(np.asarray(y, float), X.astype(float)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    ci = fit.conf_int()
    return pd.DataFrame({"coef": fit.params, "lo": ci[0], "hi": ci[1], "p": fit.pvalues}), fit


def fmt_ci(m, lo, hi, scale=100, digits=1, signed=False):
    if m is None or np.isnan(m):
        return "–"
    f = f"{{:{'+' if signed else ''}.{digits}f}}"
    return f"{f.format(scale * m)} [{f.format(scale * lo)}, {f.format(scale * hi)}]"
