"""decision_criteria: classic decision-making criteria under uncertainty."""

from .criteria import (
    CriterionResult,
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

__all__ = [
    "CriterionResult",
    "evpi",
    "expected_value",
    "hurwicz",
    "hurwicz_sensitivity",
    "laplace",
    "maximax",
    "maximin",
    "minimax_regret",
    "regret_matrix",
    "run_all",
    "summary_table",
]

__version__ = "1.0.0"
