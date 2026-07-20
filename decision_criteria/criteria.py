"""Decision-making criteria under uncertainty and risk.

Implements the classic criteria used in decision analysis:

* Maximax (optimistic)
* Maximin / Wald (pessimistic)
* Hurwicz (coefficient of optimism, alpha)
* Laplace (equal likelihood)
* Minimax Regret (Savage)
* Expected Value (when state probabilities are known)

All functions operate on a payoff matrix given as a pandas DataFrame where
rows are alternatives and columns are states of nature. Payoffs are assumed
to be profits/rewards (higher is better).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CriterionResult:
    """Result of applying a decision criterion to a payoff matrix."""

    criterion: str
    best_alternative: str
    best_value: float
    scores: pd.Series = field(repr=False)
    details: pd.DataFrame | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "criterion": self.criterion,
            "best_alternative": self.best_alternative,
            "best_value": float(self.best_value),
            "scores": {str(k): float(v) for k, v in self.scores.items()},
        }


def _validate(payoffs: pd.DataFrame) -> pd.DataFrame:
    if payoffs.empty:
        raise ValueError("Payoff matrix is empty.")
    numeric = payoffs.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Payoff matrix contains non-numeric values.")
    return numeric.astype(float)


def maximax(payoffs: pd.DataFrame) -> CriterionResult:
    """Optimistic criterion: pick the alternative with the best best-case."""
    p = _validate(payoffs)
    scores = p.max(axis=1)
    best = scores.idxmax()
    return CriterionResult("Maximax", str(best), scores[best], scores)


def maximin(payoffs: pd.DataFrame) -> CriterionResult:
    """Pessimistic (Wald) criterion: pick the best worst-case."""
    p = _validate(payoffs)
    scores = p.min(axis=1)
    best = scores.idxmax()
    return CriterionResult("Maximin", str(best), scores[best], scores)


def hurwicz(payoffs: pd.DataFrame, alpha: float = 0.5) -> CriterionResult:
    """Weighted average of best and worst case.

    score = alpha * max + (1 - alpha) * min, with alpha in [0, 1].
    alpha = 1 reduces to Maximax; alpha = 0 reduces to Maximin.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1.")
    p = _validate(payoffs)
    scores = alpha * p.max(axis=1) + (1.0 - alpha) * p.min(axis=1)
    best = scores.idxmax()
    return CriterionResult(f"Hurwicz (α={alpha:g})", str(best), scores[best], scores)


def laplace(payoffs: pd.DataFrame) -> CriterionResult:
    """Equal-likelihood criterion: average payoff across all states."""
    p = _validate(payoffs)
    scores = p.mean(axis=1)
    best = scores.idxmax()
    return CriterionResult("Laplace", str(best), scores[best], scores)


def regret_matrix(payoffs: pd.DataFrame) -> pd.DataFrame:
    """Opportunity-loss matrix: column max minus each payoff."""
    p = _validate(payoffs)
    return p.max(axis=0) - p


def minimax_regret(payoffs: pd.DataFrame) -> CriterionResult:
    """Savage criterion: minimise the maximum regret."""
    regrets = regret_matrix(payoffs)
    scores = regrets.max(axis=1)
    best = scores.idxmin()
    return CriterionResult(
        "Minimax Regret", str(best), scores[best], scores, details=regrets
    )


def expected_value(payoffs: pd.DataFrame, probabilities) -> CriterionResult:
    """Expected monetary value using known state probabilities."""
    p = _validate(payoffs)
    probs = np.asarray(probabilities, dtype=float)
    if probs.shape[0] != p.shape[1]:
        raise ValueError(
            f"Expected {p.shape[1]} probabilities, got {probs.shape[0]}."
        )
    if (probs < 0).any():
        raise ValueError("Probabilities cannot be negative.")
    if not np.isclose(probs.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Probabilities must sum to 1 (got {probs.sum():g}).")
    scores = p.mul(probs, axis=1).sum(axis=1)
    best = scores.idxmax()
    return CriterionResult("Expected Value", str(best), scores[best], scores)


def evpi(payoffs: pd.DataFrame, probabilities) -> float:
    """Expected Value of Perfect Information.

    EVPI = E[best payoff per state] - best expected value.
    """
    p = _validate(payoffs)
    probs = np.asarray(probabilities, dtype=float)
    ev_with_pi = float((p.max(axis=0) * probs).sum())
    ev_best = float(expected_value(p, probs).best_value)
    return ev_with_pi - ev_best


def hurwicz_sensitivity(payoffs: pd.DataFrame, steps: int = 101) -> pd.DataFrame:
    """Hurwicz scores for every alternative across a grid of alpha values.

    Returns a long-format DataFrame with columns: alpha, alternative, score,
    is_best. Useful for plotting which alternative is optimal as the
    optimism coefficient varies.
    """
    p = _validate(payoffs)
    alphas = np.linspace(0.0, 1.0, steps)
    rows = []
    maxima, minima = p.max(axis=1), p.min(axis=1)
    for a in alphas:
        scores = a * maxima + (1.0 - a) * minima
        best = scores.idxmax()
        for alt, s in scores.items():
            rows.append(
                {"alpha": a, "alternative": str(alt), "score": s, "is_best": alt == best}
            )
    return pd.DataFrame(rows)


def run_all(
    payoffs: pd.DataFrame,
    alpha: float = 0.5,
    probabilities=None,
) -> list[CriterionResult]:
    """Run every applicable criterion and return the list of results."""
    results = [
        maximax(payoffs),
        maximin(payoffs),
        hurwicz(payoffs, alpha),
        laplace(payoffs),
        minimax_regret(payoffs),
    ]
    if probabilities is not None:
        results.append(expected_value(payoffs, probabilities))
    return results


def summary_table(results: list[CriterionResult]) -> pd.DataFrame:
    """One-row-per-criterion comparison table."""
    return pd.DataFrame(
        [
            {
                "Criterion": r.criterion,
                "Best alternative": r.best_alternative,
                "Value": r.best_value,
            }
            for r in results
        ]
    )
