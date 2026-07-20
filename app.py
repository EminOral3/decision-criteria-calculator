"""Decision Criteria Calculator — Streamlit app.

Compare Maximax, Maximin, Hurwicz, Laplace, Minimax Regret and Expected
Value on any payoff matrix. Upload a CSV, edit the matrix inline, and
explore how the Hurwicz recommendation changes with the optimism
coefficient.
"""

import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from decision_criteria import (
    evpi,
    hurwicz_sensitivity,
    regret_matrix,
    run_all,
    summary_table,
)

st.set_page_config(
    page_title="Decision Criteria Calculator",
    page_icon="⚖️",
    layout="wide",
)

# ---------------------------------------------------------------- header
st.title("⚖️ Decision Criteria Calculator")
st.caption(
    "Decision making under uncertainty: Maximax · Maximin · Hurwicz · "
    "Laplace · Minimax Regret · Expected Value"
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("1 · Payoff matrix")
    source = st.radio(
        "Data source",
        ["Example: bike production", "Upload CSV", "Blank matrix"],
        help="Rows are alternatives, columns are states of nature. "
        "Payoffs are profits (higher is better).",
    )

    uploaded = None
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "CSV with alternatives as rows, states as columns "
            "(first column = alternative names)",
            type=["csv"],
        )

    st.header("2 · Settings")
    alpha = st.slider(
        "Hurwicz optimism coefficient (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="α = 1 is fully optimistic (Maximax), α = 0 is fully "
        "pessimistic (Maximin).",
    )
    use_probs = st.checkbox(
        "I know the state probabilities (Expected Value + EVPI)",
        value=False,
    )


def load_matrix() -> pd.DataFrame:
    if source == "Upload CSV" and uploaded is not None:
        return pd.read_csv(uploaded, index_col=0)
    if source == "Blank matrix":
        return pd.DataFrame(
            np.zeros((3, 3)),
            index=["Alternative A", "Alternative B", "Alternative C"],
            columns=["State 1", "State 2", "State 3"],
        )
    return pd.read_csv("examples/bike_production.csv", index_col=0)


base = load_matrix()

# ---------------------------------------------------------------- matrix editor
st.subheader("Payoff matrix")
st.write(
    "Edit any cell directly. Rows = alternatives, columns = states of nature."
)
payoffs = st.data_editor(base, num_rows="dynamic", use_container_width=True)
payoffs = payoffs.dropna(how="all")

probs = None
if use_probs:
    st.subheader("State probabilities")
    default = np.round(np.ones(payoffs.shape[1]) / payoffs.shape[1], 4)
    prob_df = st.data_editor(
        pd.DataFrame([default], columns=payoffs.columns, index=["P(state)"]),
        use_container_width=True,
        key="probs",
    )
    probs = prob_df.iloc[0].to_numpy(dtype=float)
    total = probs.sum()
    if not np.isclose(total, 1.0, atol=1e-6):
        st.warning(f"Probabilities sum to {total:g}, they must sum to 1.")
        probs = None

# ---------------------------------------------------------------- results
try:
    results = run_all(payoffs, alpha=alpha, probabilities=probs)
except ValueError as exc:
    st.error(f"Cannot compute criteria: {exc}")
    st.stop()

st.subheader("Recommendations")
table = summary_table(results)
best_counts = table["Best alternative"].value_counts()
consensus = best_counts.idxmax()

cols = st.columns(len(results))
for col, r in zip(cols, results):
    with col:
        st.metric(r.criterion, r.best_alternative, f"{r.best_value:,.0f}")

st.dataframe(
    table.style.format({"Value": "{:,.2f}"}),
    use_container_width=True,
    hide_index=True,
)
st.info(
    f"**{consensus}** is recommended by {best_counts.max()} of "
    f"{len(results)} criteria. Different criteria encode different risk "
    "attitudes, so disagreement between them is normal — the point is to "
    "see *why* they disagree."
)

if probs is not None:
    value = evpi(payoffs, probs)
    st.success(
        f"**EVPI (Expected Value of Perfect Information): {value:,.2f}** — "
        "the maximum you should pay for a perfect forecast of the state "
        "of nature."
    )

# ---------------------------------------------------------------- tabs
tab_scores, tab_regret, tab_sens = st.tabs(
    ["Scores by criterion", "Regret matrix", "Hurwicz sensitivity"]
)

with tab_scores:
    score_df = pd.concat(
        {r.criterion: r.scores for r in results}, axis=1
    )
    st.dataframe(
        score_df.style.format("{:,.2f}").highlight_max(axis=0, color="#c6f6d5"),
        use_container_width=True,
    )

with tab_regret:
    reg = regret_matrix(payoffs)
    st.write(
        "Regret = best payoff in that state − actual payoff. "
        "Minimax Regret picks the row whose **worst** regret is smallest."
    )
    st.dataframe(
        reg.style.format("{:,.0f}").background_gradient(cmap="Reds"),
        use_container_width=True,
    )

with tab_sens:
    st.write(
        "How the Hurwicz score of each alternative changes as the optimism "
        "coefficient α moves from 0 (pessimist) to 1 (optimist). The upper "
        "envelope shows which alternative is optimal at each α."
    )
    sens = hurwicz_sensitivity(payoffs)
    fig = px.line(
        sens,
        x="alpha",
        y="score",
        color="alternative",
        labels={"alpha": "α (optimism coefficient)", "score": "Hurwicz score"},
    )
    best_line = sens[sens["is_best"]]
    fig.add_scatter(
        x=best_line["alpha"],
        y=best_line["score"],
        mode="lines",
        line=dict(width=6, color="rgba(0,0,0,0.25)"),
        name="Optimal envelope",
    )
    fig.add_vline(x=alpha, line_dash="dash", annotation_text=f"α = {alpha:g}")
    st.plotly_chart(fig, use_container_width=True)

    switches = (
        best_line.drop_duplicates(subset="alternative", keep="first")
        .loc[:, ["alpha", "alternative"]]
        .reset_index(drop=True)
    )
    if len(switches) > 1:
        st.write("Optimal alternative by α range:")
        st.dataframe(switches, hide_index=True)

# ---------------------------------------------------------------- download
st.divider()
buffer = io.StringIO()
table.to_csv(buffer, index=False)
st.download_button(
    "Download results as CSV",
    buffer.getvalue(),
    file_name="decision_criteria_results.csv",
    mime="text/csv",
)
