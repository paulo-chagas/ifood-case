"""Generate the chart PNGs used by presentation/slides.md.

Run after both notebooks have produced data/processed/*.parquet and
data/processed/model.joblib:

    uv run python src/presentation_charts.py

Charts are sized and font-scaled for projection on a slide, not for dense
notebook reading -- larger type, fewer elements, direct labels only. The
three charts below are shown side by side on one slide, so they share a
compact figure size and font scale tuned for a one-third-slide column.

This script also prints the worked-example ranking (same customer as
notebook 2 section 6.1) and the Top-1 / Top-20% / quota figures used
verbatim in slides.md, so that a re-run after retraining flags any number
that needs to be hand-updated in the deck.
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.viz_style import CATEGORICAL, INK_MUTED, INK_PRIMARY, INK_SECONDARY, STATUS_GOOD, SURFACE

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "presentation", "charts")
RANDOM_STATE = 42

PRESENTATION_RC = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 15,
    "text.color": INK_PRIMARY,
    "axes.edgecolor": INK_MUTED,
}


def lift_chart(path: str, baseline_rate: float, top20_rate: float) -> None:
    plt.rcParams.update(PRESENTATION_RC)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    labels = ["Base histórica\n(teste)", "Top 20% segundo\no modelo"]
    values = [baseline_rate, top20_rate]
    colors = [INK_MUTED, STATUS_GOOD]

    bars = ax.bar(labels, values, color=colors, width=0.55)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=13)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.0%}",
                ha="center", fontsize=19, fontweight="bold", color=INK_PRIMARY)

    ax.annotate(
        "", xy=(1, top20_rate + 0.10), xytext=(0, baseline_rate + 0.10),
        arrowprops=dict(arrowstyle="-|>", color=CATEGORICAL[0], lw=2.2,
                         connectionstyle="arc3,rad=-0.25"),
    )
    lift = top20_rate / baseline_rate
    ax.text(0.5, 0.97, f"{lift:.1f}x mais acerto", ha="center", fontsize=13,
            color=CATEGORICAL[0], fontweight="bold", transform=ax.transData)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def top1_top20_chart(path: str, top1_value: float, top20pct_value: float) -> None:
    """Bar chart comparing net value per contact under two policies:
    Top-1 (send every customer their own best offer, 100% reach) vs.
    Top-20% (contact only the most promising fifth of customers)."""
    plt.rcParams.update(PRESENTATION_RC)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    labels = ["Top-1\n(100% da base)", "Top-20%\n(mais promissores)"]
    values = [top1_value, top20pct_value]
    colors = [CATEGORICAL[0], STATUS_GOOD]

    bars = ax.bar(labels, values, color=colors, width=0.55)
    ax.set_ylim(0, max(values) * 1.35)
    ax.set_yticks([])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=13)

    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(values) * 0.04,
                f"R$ {v:.2f}", ha="center", fontsize=19, fontweight="bold", color=INK_PRIMARY)

    mult = top20pct_value / top1_value
    ax.text(0.5, max(values) * 1.22, f"{mult:.1f}x mais valor", ha="center", fontsize=13,
            color=CATEGORICAL[0], fontweight="bold", transform=ax.transData)
    ax.set_ylabel("Valor líquido / contato", fontsize=12, color=INK_SECONDARY)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def quota_chart(path: str, quota_curve: "pd.DataFrame") -> None:
    """Line chart showing how much of the maximum projected value survives
    as a minimum bogo quota is forced onto the customers with the smallest
    opportunity cost, the ranked list's runner-up offers absorb most of the
    quota's cost. quota_curve has columns cota_bogo (0-1) and pct_do_maximo (0-1)."""
    plt.rcParams.update(PRESENTATION_RC)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    x = quota_curve["cota_bogo"] * 100
    y = quota_curve["pct_do_maximo"] * 100
    ax.plot(x, y, marker="o", markersize=7, color=CATEGORICAL[0], linewidth=2.5, zorder=3)
    ax.axhline(100, color=INK_MUTED, linestyle="--", linewidth=1.2)

    annotate_at = {0.10: (14, 6), 0.30: (14, -20)}
    for _, row in quota_curve.iterrows():
        if row["cota_bogo"] in annotate_at:
            dx, dy = annotate_at[row["cota_bogo"]]
            ax.annotate(
                f"{row['pct_do_maximo']:.0%}",
                (row["cota_bogo"] * 100, row["pct_do_maximo"] * 100),
                textcoords="offset points", xytext=(dx, dy), ha="center",
                fontsize=13, fontweight="bold", color=INK_PRIMARY,
                arrowprops=dict(arrowstyle="-", color=INK_MUTED, lw=0.8),
            )

    ax.set_ylim(55, 108)
    ax.set_xlim(-2, max(x) * 1.05)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.set_xlabel("Cota mínima de bogo", fontsize=12, color=INK_SECONDARY)
    ax.set_ylabel("% do valor máximo", fontsize=12, color=INK_SECONDARY)
    ax.tick_params(labelsize=11)
    ax.xaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")
    ax.yaxis.set_major_formatter(lambda v, pos: f"{v:.0f}%")

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def compute_real_numbers():
    """Recompute the same test split, lift, and next-best-offer simulation as
    notebook 2 (same random_state), so the presentation never drifts from the
    modeling notebook's numbers."""
    df = pd.read_parquet("data/processed/unified_offer_dataset.parquet")
    offers_catalog = pd.read_parquet("data/processed/offers_clean.parquet")
    model = joblib.load("data/processed/model.joblib")

    numeric = [
        "min_value", "discount_value", "duration_days", "age", "credit_card_limit", "tenure_days",
        "prior_transaction_count", "prior_total_spend", "prior_avg_transaction_value", "days_since_last_transaction",
        "generosity_ratio", "stretch_ratio",
        "prior_offers_received_count", "prior_view_rate", "prior_offer_success_rate", "days_since_last_offer_received",
    ]
    boolean = ["has_email", "has_mobile", "has_social", "has_web", "is_missing_demographics", "has_prior_offer_history"]
    categorical = ["offer_type", "gender", "last_offer_outcome"]
    customer_state_cols = [
        "account_id", "age", "gender", "credit_card_limit", "is_missing_demographics", "tenure_days",
        "prior_transaction_count", "prior_total_spend", "prior_avg_transaction_value", "days_since_last_transaction",
        "prior_offers_received_count", "prior_view_rate", "prior_offer_success_rate",
        "has_prior_offer_history", "days_since_last_offer_received", "last_offer_outcome",
    ]

    df["gender"] = df["gender"].fillna("unknown")
    for c in boolean:
        df[c] = df[c].astype(int)

    X = df[numeric + boolean + categorical].copy()
    for c in categorical:
        X[c] = X[c].astype("category")
    y = df["offer_success"].astype(int).values
    groups = df["account_id"].values

    # Same held-out 15% test split as notebook 2 (85/15 by customer) -- only the
    # test indices are needed here, since the charts only score the test set.
    splitter_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE)
    _, test_idx = next(splitter_test.split(X, y, groups=groups))
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    p = model.predict_proba(X_test)[:, 1]
    order = np.argsort(-p)
    top20 = order[: int(len(p) * 0.2)]

    baseline_rate = y_test.mean()
    top20_rate = y_test[top20].mean()

    test_df = df.iloc[test_idx].reset_index(drop=True).copy()
    fallback_ticket = df.loc[df["prior_transaction_count"] > 0, "prior_avg_transaction_value"].mean()
    test_df["revenue_proxy"] = np.where(
        test_df["prior_transaction_count"] > 0, test_df["prior_avg_transaction_value"], fallback_ticket
    )
    test_df["net_value_realized"] = test_df["offer_success"].astype(int) * (test_df["revenue_proxy"] - test_df["discount_value"])
    realized_value = test_df["net_value_realized"].mean()

    # next-best-offer grid: score all 10 candidate offers per historical decision
    customer_state = test_df[customer_state_cols + ["revenue_proxy"]].reset_index().rename(columns={"index": "decision_id"})
    offers_small = offers_catalog[[
        "offer_id", "offer_type", "min_value", "discount_value", "duration_days", "generosity_ratio",
        "has_email", "has_mobile", "has_social", "has_web",
    ]]
    grid = customer_state.merge(offers_small, how="cross")
    grid["is_missing_demographics"] = grid["is_missing_demographics"].astype(int)
    grid["has_prior_offer_history"] = grid["has_prior_offer_history"].astype(int)
    for c in ["has_email", "has_mobile", "has_social", "has_web"]:
        grid[c] = grid[c].astype(int)
    grid["offer_type"] = pd.Categorical(grid["offer_type"], categories=X_test["offer_type"].cat.categories)
    grid["gender"] = pd.Categorical(grid["gender"], categories=X_test["gender"].cat.categories)
    grid["last_offer_outcome"] = pd.Categorical(grid["last_offer_outcome"], categories=X_test["last_offer_outcome"].cat.categories)

    # stretch_ratio depends on the CANDIDATE offer's min_value, so it must be
    # recomputed per grid row -- same fallback-ticket logic as the training set.
    effective_ticket = grid["prior_avg_transaction_value"].where(grid["prior_transaction_count"] > 0, fallback_ticket)
    grid["stretch_ratio"] = np.where(grid["min_value"] == 0, 0.0, grid["min_value"] / effective_ticket)

    grid["p_success"] = model.predict_proba(grid[numeric + boolean + categorical])[:, 1]
    grid["net_value"] = grid["p_success"] * (grid["revenue_proxy"] - grid["discount_value"])

    winner = grid.loc[grid.groupby("decision_id")["net_value"].idxmax()].set_index("decision_id")
    top1_value = winner["net_value"].mean()

    # Top-20%: contact only the customers whose own best offer has the
    # highest projected value, same logic as notebook 2 section 6.4.
    winner_sorted = winner.sort_values("net_value", ascending=False)
    k20 = int(round(len(winner_sorted) * 0.20))
    top20pct_value = winner_sorted.iloc[:k20]["net_value"].mean()
    bogo_share_top1 = (winner["offer_type"] == "bogo").mean()
    bogo_share_top20pct = (winner_sorted.iloc[:k20]["offer_type"] == "bogo").mean()

    # Quota trade-off curve, same logic as notebook 2 section 6.5: force bogo
    # onto the X% of decisions with the smallest opportunity cost (gap
    # between the true winner and that customer's best bogo alternative),
    # to show the ranked list's runner-up offers absorbing a business rule.
    bogo_grid = grid[grid["offer_type"] == "bogo"]
    best_bogo = bogo_grid.loc[bogo_grid.groupby("decision_id")["net_value"].idxmax()].set_index("decision_id")
    opportunity_cost = (winner["net_value"] - best_bogo["net_value"]).sort_values()
    baseline_mean = winner["net_value"].mean()

    quota_rows = []
    for q in [0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]:
        k = int(round(len(opportunity_cost) * q))
        forced_ids = opportunity_cost.index[:k]
        values = winner["net_value"].copy()
        values.loc[forced_ids] = best_bogo.loc[forced_ids, "net_value"]
        quota_rows.append({"cota_bogo": q, "pct_do_maximo": values.mean() / baseline_mean})
    quota_curve = pd.DataFrame(quota_rows)

    # Worked example: same customer selection rule as notebook 2 section 6.1
    # (typical purchase history, neither new nor super-active), printed here
    # so a retrain flags if the numbers hand-copied into slides.md go stale.
    candidatos = test_df[(test_df["prior_transaction_count"] > 3) & (test_df["prior_transaction_count"] < 8)]
    exemplo_id = candidatos.index[10]
    exemplo_grid = grid[grid["decision_id"] == exemplo_id].sort_values("net_value", ascending=False)

    return (baseline_rate, top20_rate, realized_value, top1_value, top20pct_value,
            bogo_share_top1, bogo_share_top20pct, quota_curve, exemplo_id, test_df, exemplo_grid)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    (baseline_rate, top20_rate, realized_value, top1_value, top20pct_value,
     bogo_share_top1, bogo_share_top20pct, quota_curve, exemplo_id, test_df, exemplo_grid) = compute_real_numbers()
    print(
        f"baseline_rate={baseline_rate:.3f} top20_rate={top20_rate:.3f} "
        f"realized_value={realized_value:.2f} top1_value={top1_value:.2f} top20pct_value={top20pct_value:.2f} "
        f"top20pct_multiple={top20pct_value / top1_value:.2f}"
    )
    print(f"bogo_share_top1={bogo_share_top1:.1%} bogo_share_top20pct={bogo_share_top20pct:.1%}")
    print("\nquota curve:")
    print(quota_curve.to_string(index=False))
    print("\nWorked example for slide 2 (account_id:", test_df.loc[exemplo_id, "account_id"], ")")
    print(exemplo_grid[["offer_type", "min_value", "discount_value", "p_success", "net_value"]].head(3).to_string(index=False))

    lift_chart(os.path.join(OUT_DIR, "lift_chart.png"), baseline_rate, top20_rate)
    top1_top20_chart(os.path.join(OUT_DIR, "top1_top20_chart.png"), top1_value, top20pct_value)
    quota_chart(os.path.join(OUT_DIR, "quota_chart.png"), quota_curve)
    print("charts written to", OUT_DIR)
