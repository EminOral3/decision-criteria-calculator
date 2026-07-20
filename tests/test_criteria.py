import numpy as np
import pandas as pd
import pytest

from decision_criteria import (
    evpi,
    expected_value,
    hurwicz,
    hurwicz_sensitivity,
    laplace,
    maximax,
    maximin,
    minimax_regret,
    regret_matrix,
    run_all,
    summary_table,
)


@pytest.fixture
def payoffs():
    """Small 3x3 matrix with hand-computed expected results."""
    return pd.DataFrame(
        {
            "S1": [50, 20, -10],
            "S2": [30, 40, 60],
            "S3": [10, 35, 90],
        },
        index=["A", "B", "C"],
    )


def test_maximax(payoffs):
    r = maximax(payoffs)
    assert r.best_alternative == "C"
    assert r.best_value == 90


def test_maximin(payoffs):
    r = maximin(payoffs)
    # worst cases: A=10, B=20, C=-10 -> B
    assert r.best_alternative == "B"
    assert r.best_value == 20


def test_hurwicz(payoffs):
    r = hurwicz(payoffs, alpha=0.5)
    # A: 0.5*50+0.5*10=30, B: 0.5*40+0.5*20=30, C: 0.5*90+0.5*(-10)=40
    assert r.best_alternative == "C"
    assert r.best_value == 40


def test_hurwicz_extremes(payoffs):
    assert hurwicz(payoffs, 1.0).best_alternative == maximax(payoffs).best_alternative
    assert hurwicz(payoffs, 0.0).best_alternative == maximin(payoffs).best_alternative


def test_hurwicz_invalid_alpha(payoffs):
    with pytest.raises(ValueError):
        hurwicz(payoffs, 1.5)


def test_laplace(payoffs):
    r = laplace(payoffs)
    # means: A=30, B=95/3≈31.67, C=140/3≈46.67 -> C
    assert r.best_alternative == "C"
    assert r.best_value == pytest.approx(140 / 3)


def test_regret_matrix(payoffs):
    reg = regret_matrix(payoffs)
    # column maxima: S1=50, S2=60, S3=90
    assert reg.loc["A", "S1"] == 0
    assert reg.loc["C", "S1"] == 60
    assert reg.loc["A", "S3"] == 80


def test_minimax_regret(payoffs):
    r = minimax_regret(payoffs)
    # max regrets: A=80, B=55, C=60 -> B
    assert r.best_alternative == "B"
    assert r.best_value == 55


def test_expected_value(payoffs):
    probs = [0.5, 0.3, 0.2]
    r = expected_value(payoffs, probs)
    # A: 25+9+2=36, B: 10+12+7=29, C: -5+18+18=31 -> A
    assert r.best_alternative == "A"
    assert r.best_value == pytest.approx(36)


def test_expected_value_bad_probs(payoffs):
    with pytest.raises(ValueError):
        expected_value(payoffs, [0.5, 0.5, 0.5])
    with pytest.raises(ValueError):
        expected_value(payoffs, [0.5, 0.5])


def test_evpi(payoffs):
    probs = [0.5, 0.3, 0.2]
    # E[best per state] = 0.5*50 + 0.3*60 + 0.2*90 = 61; best EV = 36
    assert evpi(payoffs, probs) == pytest.approx(25)


def test_hurwicz_sensitivity_shape(payoffs):
    df = hurwicz_sensitivity(payoffs, steps=11)
    assert len(df) == 11 * 3
    assert set(df.columns) == {"alpha", "alternative", "score", "is_best"}
    # exactly one best per alpha
    assert (df.groupby("alpha")["is_best"].sum() == 1).all()


def test_run_all_and_summary(payoffs):
    results = run_all(payoffs, alpha=0.5, probabilities=[0.5, 0.3, 0.2])
    table = summary_table(results)
    assert len(table) == 6
    assert "Best alternative" in table.columns


def test_non_numeric_rejected():
    bad = pd.DataFrame({"S1": [1, "x"]}, index=["A", "B"])
    with pytest.raises(ValueError):
        maximax(bad)


def test_bike_example_consistency():
    """Sanity checks on the bundled newsvendor example."""
    df = pd.read_csv("examples/bike_production.csv", index_col=0)
    assert maximax(df).best_alternative == "Produce 2000"
    assert maximin(df).best_alternative == "Produce 1200"
    assert minimax_regret(df).best_value >= 0
