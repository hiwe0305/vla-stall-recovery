"""Interval estimates. All values are percentages or percentage points, rounded to one decimal."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from ..config import protocol

T_975 = {10: 2.262, 9: 2.306}  # 97.5% quantile of t with (number of kitchens - 1) degrees of freedom


def pct(x: float, digits: int = 1) -> float:
    return round(100 * float(x), digits)


def bootstrap(values, clusters) -> dict:
    """Mean with a percentile bootstrap that resamples clusters (starting scenes), so that all
    values from one scene stay together."""
    cfg = protocol()["analysis"]
    groups = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    total = np.array([sum(v) for v in groups.values()], float)
    size = np.array([len(v) for v in groups.values()], float)
    draw = np.random.default_rng(cfg["seed"]).integers(0, len(total), (cfg["n_boot"], len(total)))
    means = total[draw].sum(1) / size[draw].sum(1)
    q = [pct(v) for v in np.percentile(means, [2.5, 5, 95, 97.5])]
    return {
        "est": pct(total.sum() / size.sum()),
        "ci95": [q[0], q[3]],
        "ci90": [q[1], q[2]],
        "n": int(size.sum()),
        "scenes": len(total),
    }


def bootstrap_difference(a, b) -> dict:
    """Difference of the means of two independent samples (episodes from disjoint scenes)."""
    cfg = protocol()["analysis"]
    rng = np.random.default_rng(cfg["seed"])
    a, b = np.asarray(a, float), np.asarray(b, float)
    ma, mb = (x[rng.integers(0, len(x), (cfg["n_boot"], len(x)))].mean(1) for x in (a, b))
    return {"est": pct(a.mean() - b.mean()), "ci95": [pct(q) for q in np.percentile(ma - mb, [2.5, 97.5])]}


def cluster_t(values, clusters) -> dict:
    """Mean with a cluster-robust t interval, for the few kitchens the scenes lie in."""
    x, clusters = np.asarray(values, float), list(clusters)
    names = sorted(set(clusters))
    k = len(names)
    sums = np.array([sum(v - x.mean() for v, c in zip(x, clusters) if c == name) for name in names])
    se = np.sqrt(k / (k - 1) * (sums**2).sum()) / len(x)
    return {"est": pct(x.mean()), "ci95": [pct(x.mean() + s * T_975[k] * se) for s in (-1, 1)], "kitchens": k}


def equal_weight(values, strata, clusters) -> dict:
    """Mean of the stratum means, each stratum (task or run) with the same weight; the bootstrap
    resamples clusters."""
    cfg = protocol()["analysis"]
    seeds, names = sorted(set(clusters)), list(dict.fromkeys(strata))
    col = {c: i for i, c in enumerate(seeds)}
    total, size = np.zeros((len(names), len(seeds))), np.zeros((len(names), len(seeds)))
    for v, s, c in zip(values, strata, clusters):
        total[names.index(s), col[c]] += v
        size[names.index(s), col[c]] += 1
    rng = np.random.default_rng(cfg["seed"])
    weight = np.array(
        [np.bincount(rng.integers(0, len(seeds), len(seeds)), minlength=len(seeds)) for _ in range(cfg["n_boot"])]
    ).T
    means = ((total @ weight) / (size @ weight)).mean(0)
    return {
        "est": pct((total.sum(1) / size.sum(1)).mean()),
        "ci95": [pct(q) for q in np.percentile(means, [2.5, 97.5])],
    }


def _tail(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2))


def p_values(values, clusters, margin: float) -> tuple[float, float]:
    """Two-sided p against a mean of zero, and p of the equivalence test with +-`margin`. Both are
    normal, with the standard error of the cluster bootstrap."""
    cfg = protocol()["analysis"]
    groups = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    total = np.array([sum(v) for v in groups.values()], float)
    size = np.array([len(v) for v in groups.values()], float)
    draw = np.random.default_rng(cfg["seed"]).integers(0, len(total), (cfg["n_boot"], len(total)))
    se = float((total[draw].sum(1) / size[draw].sum(1)).std())
    est = abs(float(total.sum() / size.sum()))
    return 2 * _tail(est / se), _tail((margin - est) / se)


def holm(p: dict) -> dict:
    """Holm-adjusted p values."""
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, (len(p) - i) * p[k]))
        out[k] = top
    return out


def beta_binomial(counts: dict[int, int], n: int) -> tuple[float, float]:
    """Maximum-likelihood a, b of a beta-binomial for how many of n rollouts succeeded at each stall
    (successes -> number of stalls), from a grid."""

    def lbeta(x, y):
        return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)

    def likelihood(ab):
        a, b = ab
        return sum(m * (lbeta(a + k, b + n - k) - lbeta(a, b)) for k, m in counts.items())

    a, b = max(((a, b) for a in np.geomspace(0.005, 3, 200) for b in np.geomspace(0.05, 40, 200)), key=likelihood)
    return float(a), float(b)


def slope_within(values, x, strata, clusters) -> dict:
    """Slope of values on x from least squares with one intercept per stratum; the bootstrap
    resamples clusters."""
    cfg = protocol()["analysis"]
    names, seeds = sorted(set(strata)), sorted(set(clusters))
    row = {c: i for i, c in enumerate(seeds)}
    X = np.array([[a] + [s == n for n in names] for a, s in zip(x, strata)], float)
    k = X.shape[1]
    xx, xy = np.zeros((len(seeds), k, k)), np.zeros((len(seeds), k))
    for i, (v, c) in enumerate(zip(values, clusters)):
        xx[row[c]] += np.outer(X[i], X[i])
        xy[row[c]] += X[i] * v

    def fit(w):
        return (np.linalg.pinv(np.tensordot(w, xx, 1)) @ np.tensordot(w, xy, 1)[..., None])[:, 0, 0]

    n = len(seeds)
    w = np.random.default_rng(cfg["seed"]).multinomial(n, np.ones(n) / n, cfg["n_boot"]).astype(float)
    return {
        "est": pct(fit(np.ones((1, n)))[0]),
        "ci95": [pct(q) for q in np.percentile(fit(w), [2.5, 97.5])],
        "n": len(X),
    }


def reading(d: dict, margin: float, harm_rule: bool = True) -> str:
    """The decision rule written down before the runs."""
    lo, hi = d["ci90"]
    if d["est"] >= margin and lo > 0:
        return "benefit"
    if harm_rule and d["est"] <= -margin and hi < 0:
        return "harm"
    if -margin < lo and hi < margin:
        return "equivalent"
    return "inconclusive"
