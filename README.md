# ⚖️ Decision Criteria Calculator

**🔗 Live demo:** https://decision-criteria-calculator.streamlit.app

A Python library + interactive [Streamlit](https://streamlit.io) app for **decision making under uncertainty**. Give it any payoff matrix (alternatives × states of nature) and it compares six classic decision criteria side by side:

| Criterion | Risk attitude | Rule |
|---|---|---|
| **Maximax** | Optimistic | Pick the best best-case |
| **Maximin (Wald)** | Pessimistic | Pick the best worst-case |
| **Hurwicz** | Tunable (α) | `α·max + (1−α)·min` |
| **Laplace** | Neutral, no information | Average across states |
| **Minimax Regret (Savage)** | Regret-averse | Minimise the maximum opportunity loss |
| **Expected Value** | Risk-neutral, known probabilities | Probability-weighted average, plus **EVPI** |

The app also includes an **α-sensitivity analysis** for the Hurwicz criterion: an interactive chart showing exactly at which optimism level the recommended alternative switches.

> Inspired by an *Introduction to Risk Analysis and Management* course. The bundled example (`examples/bike_production.csv`) is a newsvendor-style production planning problem: how many bikes to produce when demand is uncertain.

## 🚀 Quick start

```bash
git clone https://github.com/EminOral3/decision-criteria-calculator.git
cd decision-criteria-calculator
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501, load the example or upload your own CSV (rows = alternatives, columns = states, first column = alternative names).

## 🐍 Use it as a library

```python
import pandas as pd
from decision_criteria import run_all, summary_table, hurwicz, evpi

payoffs = pd.read_csv("examples/bike_production.csv", index_col=0)

results = run_all(payoffs, alpha=0.5, probabilities=None)
print(summary_table(results))

# Individual criteria
r = hurwicz(payoffs, alpha=0.7)
print(r.best_alternative, r.best_value)
```

With known state probabilities:

```python
probs = [0.05, 0.10, 0.15, 0.20, 0.15, 0.15, 0.10, 0.05, 0.05]
results = run_all(payoffs, alpha=0.5, probabilities=probs)
print(evpi(payoffs, probs))  # value of a perfect forecast
```

## 🧪 Tests

All criteria are verified against hand-computed examples:

```bash
pytest
```

## 📁 Project structure

```
decision-criteria-calculator/
├── app.py                     # Streamlit UI
├── decision_criteria/
│   ├── __init__.py
│   └── criteria.py            # All criteria + sensitivity + EVPI
├── examples/
│   └── bike_production.csv    # Newsvendor example payoff matrix
├── tests/
│   └── test_criteria.py
└── requirements.txt
```

## 📚 A 60-second theory refresher

When you must choose an alternative but don't know which state of nature will occur, there is no single "correct" answer — different criteria encode different **risk attitudes**. Maximax is what a pure optimist does; Maximin is the choice of someone who plans for the worst; Hurwicz interpolates between the two with an optimism coefficient α; Laplace assumes total ignorance means equal likelihood; Minimax Regret minimises the "if only I had known" feeling; and Expected Value applies when you can actually estimate probabilities. Seeing all six at once — and where they disagree — is the whole point of this tool.

## 📄 License

MIT
