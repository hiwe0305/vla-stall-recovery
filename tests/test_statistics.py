import numpy as np
import pytest

from stallrec.analysis.statistics import (
    beta_binomial,
    bootstrap,
    bootstrap_difference,
    cluster_t,
    equal_weight,
    holm,
    p_values,
    slope_within,
)


def test_bootstrap_matches_the_normal_interval():
    x = np.random.default_rng(1).normal(0.1, 0.5, 400)
    d = bootstrap(x, range(400))
    half = 1.96 * x.std() / 20
    assert d["est"] == round(100 * x.mean(), 1) and d["scenes"] == d["n"] == 400
    assert np.allclose(d["ci95"], [100 * (x.mean() - half), 100 * (x.mean() + half)], atol=0.35)
    assert d["ci95"][0] < d["ci90"][0] < d["est"] < d["ci90"][1] < d["ci95"][1]


def test_bootstrap_keeps_scenes_together():
    """Copies of the same values add no information."""
    x = np.random.default_rng(2).normal(size=100)
    once, thrice = bootstrap(x, range(100)), bootstrap(np.tile(x, 3), np.tile(np.arange(100), 3))
    assert once["ci95"] == thrice["ci95"] and thrice["n"] == 300


def test_cluster_t():
    values, clusters = [0.0, 0.2, 0.1, 0.3] * 5, [i for i in range(10) for _ in range(2)]
    d = cluster_t(values, clusters)
    means = np.array([0.1, 0.2] * 5)
    se = means.std(ddof=1) / np.sqrt(10)
    assert d["kitchens"] == 10 and d["ci95"] == pytest.approx(
        [100 * (0.15 - 2.262 * se), 100 * (0.15 + 2.262 * se)], abs=0.06
    )


def test_equal_weight():
    values, tasks = [0] * 60 + [1] * 20, ["a"] * 60 + ["b"] * 20  # the plain mean would be 25
    d = equal_weight(values, tasks, range(80))
    assert d["est"] == 50.0 and d["ci95"] == [50.0, 50.0]


def test_difference_of_independent_samples():
    d = bootstrap_difference(np.r_[np.ones(60), np.zeros(40)], np.r_[np.ones(20), np.zeros(80)])
    assert d["est"] == 40.0 and 26 < d["ci95"][0] < 29 and 51 < d["ci95"][1] < 54


def test_holm():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_p_values_match_the_normal_test():
    x = np.random.default_rng(3).normal(0.0, 0.5, 400)
    x += 0.049 - x.mean()  # est / se = 1.96
    x = 0.049 + (x - 0.049) * 0.5 / x.std()
    zero, equal = p_values(x, range(400), 0.09)
    assert zero == pytest.approx(0.05, abs=0.01) and equal == pytest.approx(0.05, abs=0.01)


def test_slope_within_strata():
    """The slope inside each task, not the difference between tasks."""
    x = np.tile(np.arange(10.0), 2)
    task = ["a"] * 10 + ["b"] * 10
    d = slope_within(0.02 * x + np.repeat([0.0, -5.0], 10), x, task, range(20))
    assert d["est"] == 2.0 and d["ci95"] == [2.0, 2.0]


def test_beta_binomial_recovers_the_parameters():
    rng = np.random.default_rng(4)
    wins = rng.binomial(4, rng.beta(0.5, 2.0, 50_000))
    a, b = beta_binomial({k: int((wins == k).sum()) for k in range(5)}, 4)
    assert a == pytest.approx(0.5, rel=0.06) and b == pytest.approx(2.0, rel=0.06)
