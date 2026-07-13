"""Reconstruct per-customer offer journeys (received -> viewed -> completed) and
label each ``offer received`` instance as successful or not.

The raw event log only tells us *that* a customer received/viewed/completed an
offer, not which specific receipt a given view/completion belongs to -- and the
same offer can be sent to the same customer more than once, with validity
windows that can overlap. We resolve this with a documented heuristic:

    The k-th "offer received" event for a given (customer, offer) pair is
    paired with the k-th "offer viewed" / "offer completed" event for that
    same pair (FIFO matching), and the pairing is only kept if the viewed/
    completed timestamp actually falls inside the receipt's validity window
    (``[time_received, time_received + duration_days]``).

This is a reasonable approximation, not a perfect reconstruction -- see the
assumptions section in notebooks/1_data_processing.ipynb.

Success definition:
    - bogo / discount: viewed AND completed AND viewed before (or at) completion
      -- i.e. the customer plausibly redeemed *because* they saw the offer.
    - informational (no "offer completed" event exists for this type): viewed
      AND a regular "transaction" happened within the offer's validity window
      after the view.
"""

from pyspark.sql import DataFrame, Window, functions as F


def _sequence_within_pair(df: DataFrame, time_col: str, seq_col: str) -> DataFrame:
    """Number events per (account_id, offer_id) in chronological order."""
    w = Window.partitionBy("account_id", "offer_id").orderBy(time_col)
    return df.withColumn(seq_col, F.row_number().over(w))


def build_offer_journeys(transactions_df: DataFrame, offers_df: DataFrame) -> DataFrame:
    """Return one row per ``offer received`` instance with viewed/completed/label."""
    received = _sequence_within_pair(
        transactions_df.filter(F.col("event") == "offer received")
        .select("account_id", "offer_id", F.col("time_since_test_start_days").alias("time_received")),
        "time_received",
        "recv_seq",
    )
    viewed = _sequence_within_pair(
        transactions_df.filter(F.col("event") == "offer viewed")
        .select("account_id", "offer_id", F.col("time_since_test_start_days").alias("time_viewed")),
        "time_viewed",
        "recv_seq",
    )
    completed = _sequence_within_pair(
        transactions_df.filter(F.col("event") == "offer completed")
        .select("account_id", "offer_id", F.col("time_since_test_start_days").alias("time_completed")),
        "time_completed",
        "recv_seq",
    )
    purchases = transactions_df.filter(F.col("event") == "transaction").select(
        "account_id", F.col("time_since_test_start_days").alias("time_purchase")
    )

    journeys = (
        received.join(offers_df.select("offer_id", "duration_days"), "offer_id", "left")
        .withColumn("window_end", F.col("time_received") + F.col("duration_days"))
        .join(viewed, on=["account_id", "offer_id", "recv_seq"], how="left")
        .join(completed, on=["account_id", "offer_id", "recv_seq"], how="left")
    )

    # Drop matches where the paired event falls outside the receipt's validity window.
    journeys = journeys.withColumn(
        "time_viewed",
        F.when(
            F.col("time_viewed").between(F.col("time_received"), F.col("window_end")),
            F.col("time_viewed"),
        ),
    ).withColumn(
        "time_completed",
        F.when(
            F.col("time_completed").between(F.col("time_received"), F.col("window_end")),
            F.col("time_completed"),
        ),
    )

    journeys = journeys.join(
        offers_df.select("offer_id", "offer_type"), "offer_id", "left"
    )

    is_bogo_or_discount = F.col("offer_type").isin("bogo", "discount")
    bogo_discount_success = (
        F.col("time_viewed").isNotNull()
        & F.col("time_completed").isNotNull()
        & (F.col("time_viewed") <= F.col("time_completed"))
    )

    # For informational offers: any purchase strictly after the view, within window.
    informational_candidates = journeys.filter(
        ~is_bogo_or_discount & F.col("time_viewed").isNotNull()
    ).select("account_id", "offer_id", "recv_seq", "time_viewed", "window_end")

    informational_hits = (
        informational_candidates.join(purchases, on="account_id", how="left")
        .filter(
            F.col("time_purchase").isNotNull()
            & (F.col("time_purchase") > F.col("time_viewed"))
            & (F.col("time_purchase") <= F.col("window_end"))
        )
        .groupBy("account_id", "offer_id", "recv_seq")
        .agg(F.min("time_purchase").alias("informational_success_time"))
    )

    journeys = journeys.join(
        informational_hits, on=["account_id", "offer_id", "recv_seq"], how="left"
    )

    journeys = journeys.withColumn(
        "offer_success",
        F.when(is_bogo_or_discount, bogo_discount_success).otherwise(
            F.col("informational_success_time").isNotNull()
        ),
    ).withColumn("offer_viewed", F.col("time_viewed").isNotNull()).withColumn(
        "offer_completed", F.col("time_completed").isNotNull()
    )

    # When does this journey's outcome become observable? A success materializes
    # at the completion (bogo/discount) or at the qualifying purchase
    # (informational); a failure is only final once the validity window closes.
    # ``add_offer_history_features`` uses this to build features that only see
    # outcomes already known at the moment of the next send.
    journeys = journeys.withColumn(
        "outcome_known_at",
        F.when(
            F.col("offer_success"),
            F.when(is_bogo_or_discount, F.col("time_completed")).otherwise(
                F.col("informational_success_time")
            ),
        ).otherwise(F.col("window_end")),
    )

    return journeys.drop("informational_success_time", "duration_days", "offer_type")


def add_behavioral_features(journeys_df: DataFrame, transactions_df: DataFrame) -> DataFrame:
    """Add leakage-safe pre-receipt behavioral stats for each offer-received instance."""
    purchases = transactions_df.filter(F.col("event") == "transaction").select(
        "account_id",
        F.col("time_since_test_start_days").alias("time_purchase"),
        F.col("amount").alias("purchase_amount"),
    )

    prior_purchases = (
        journeys_df.select("account_id", "offer_id", "recv_seq", "time_received")
        .join(purchases, on="account_id", how="left")
        .filter(F.col("time_purchase") < F.col("time_received"))
    )

    behavioral = prior_purchases.groupBy("account_id", "offer_id", "recv_seq").agg(
        F.count("time_purchase").alias("prior_transaction_count"),
        F.sum("purchase_amount").alias("prior_total_spend"),
        F.avg("purchase_amount").alias("prior_avg_transaction_value"),
        F.max("time_purchase").alias("_last_purchase_time"),
    )

    joined = journeys_df.join(
        behavioral, on=["account_id", "offer_id", "recv_seq"], how="left"
    ).withColumn(
        "days_since_last_transaction", F.col("time_received") - F.col("_last_purchase_time")
    )

    return (
        joined.fillna(
            {"prior_transaction_count": 0, "prior_total_spend": 0.0, "prior_avg_transaction_value": 0.0}
        ).drop("_last_purchase_time")
    )


def add_offer_history_features(journeys_df: DataFrame) -> DataFrame:
    """Add features summarizing the customer's own history *with offers*
    (any offer_id, strictly before this receipt) -- marketing engagement and
    momentum signals, distinct from the organic-purchase behavioral features
    in ``add_behavioral_features``.

    Nothing here measures whether the customer buys things (that's
    ``add_behavioral_features``); it measures whether they respond to
    *marketing* -- a customer who buys often but never opens an offer looks
    very different from one who reliably converts.

    All outcome-derived signals use only what was **observable at the moment
    of the current send**: offer windows overlap the send schedule, so a
    previously received offer may be viewed or completed only *after* the
    current send. Counting those as viewed/successful would leak future
    information into the features (and would be impossible to reproduce in
    production). A prior offer therefore counts as viewed/successful only if
    the view/outcome materialized strictly before the current send; an offer
    still pending at send time counts as "no success yet" -- exactly what a
    production system would compute.
    """
    overall = journeys_df.select(
        F.avg(F.col("offer_viewed").cast("int")).alias("view_rate"),
        F.avg(F.col("offer_success").cast("int")).alias("success_rate"),
    ).first()
    overall_view_rate, overall_success_rate = overall["view_rate"], overall["success_rate"]

    viewed_by_send = (
        F.col("prior.time_viewed").isNotNull()
        & (F.col("prior.time_viewed") < F.col("cur.time_received"))
    ).cast("int")
    success_by_send = (
        F.col("prior.offer_success")
        & (F.col("prior.outcome_known_at") < F.col("cur.time_received"))
    ).cast("int")

    prior = (
        journeys_df.alias("cur")
        .join(journeys_df.alias("prior"), on=F.col("cur.account_id") == F.col("prior.account_id"))
        .filter(F.col("prior.time_received") < F.col("cur.time_received"))
        .groupBy(F.col("cur.account_id"), F.col("cur.offer_id"), F.col("cur.recv_seq"))
        .agg(
            F.count("prior.time_received").alias("prior_offers_received_count"),
            F.avg(viewed_by_send).alias("prior_view_rate"),
            F.avg(success_by_send).alias("prior_offer_success_rate"),
            F.max("prior.time_received").alias("_last_offer_time"),
            F.max_by(
                F.when(success_by_send == 1, F.lit("success")).otherwise(F.lit("fail")),
                F.col("prior.time_received"),
            ).alias("last_offer_outcome"),
        )
    )

    joined = journeys_df.join(prior, on=["account_id", "offer_id", "recv_seq"], how="left")

    joined = (
        joined.withColumn(
            "has_prior_offer_history", F.col("prior_offers_received_count").isNotNull()
        )
        .withColumn(
            "days_since_last_offer_received", F.col("time_received") - F.col("_last_offer_time")
        )
        .withColumn("last_offer_outcome", F.coalesce(F.col("last_offer_outcome"), F.lit("none")))
        .fillna(
            {
                "prior_offers_received_count": 0,
                "prior_view_rate": overall_view_rate,
                "prior_offer_success_rate": overall_success_rate,
            }
        )
    )

    return joined.drop("_last_offer_time")


def add_offer_fit_ratios(df: DataFrame) -> DataFrame:
    """Add ``stretch_ratio``: how large the offer's spend threshold is relative
    to the customer's own typical basket (customers with no prior purchases
    fall back to the population's average ticket, same pattern used for the
    business-impact revenue proxy in notebook 2). Offers with no minimum spend
    (``min_value == 0``, e.g. informational) get a ratio of 0 -- trivially not
    a stretch.

    ``generosity_ratio`` (discount relative to the required spend) is a pure
    offer attribute and is computed once in ``clean_offers`` instead.
    """
    fallback_ticket = df.filter(F.col("prior_transaction_count") > 0).select(
        F.avg("prior_avg_transaction_value")
    ).first()[0]

    effective_ticket = F.when(
        F.col("prior_transaction_count") > 0, F.col("prior_avg_transaction_value")
    ).otherwise(F.lit(fallback_ticket))

    return df.withColumn(
        "stretch_ratio",
        F.when(F.col("min_value") == 0, F.lit(0.0)).otherwise(F.col("min_value") / effective_ticket),
    )
