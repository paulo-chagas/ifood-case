"""Cleaning functions for the three raw iFood datasets (offers, profile, transactions).

Raw data quirks handled here (see notebooks/1_data_processing.ipynb for the full
narrative and EDA that motivates each decision):

- ``profile.json``: 2,175 customers share ``age == 118`` together with
  ``gender is null`` and ``credit_card_limit is null`` -- an encoded missing value for
  "demographics not provided", not a real age. We null it out and add a flag.
- ``transactions.json``: the nested ``value`` struct stores the offer id under two
  different keys depending on the event type -- ``"offer id"`` (with a space) for
  ``offer received`` / ``offer viewed``, and ``offer_id`` (underscore) for
  ``offer completed``. We coalesce both into a single ``offer_id`` column.
"""

from pyspark.sql import DataFrame, functions as F

MISSING_AGE_CODE = 118


def clean_offers(offers_df: DataFrame) -> DataFrame:
    """Rename id -> offer_id, cast duration to int days, one-hot encode channels,
    and add ``generosity_ratio`` (discount relative to the required spend --
    a pure offer attribute, so it's computed once here rather than per row of
    the unified dataset). Offers with no minimum spend (``min_value == 0``,
    e.g. informational) get a ratio of 0, matching their 0 discount_value.
    """
    return (
        offers_df.withColumnRenamed("id", "offer_id")
        .withColumn("duration_days", F.col("duration").cast("int"))
        .withColumn("has_email", F.array_contains("channels", "email"))
        .withColumn("has_mobile", F.array_contains("channels", "mobile"))
        .withColumn("has_social", F.array_contains("channels", "social"))
        .withColumn("has_web", F.array_contains("channels", "web"))
        .withColumn(
            "generosity_ratio",
            F.when(F.col("min_value") == 0, F.lit(0.0)).otherwise(
                F.col("discount_value") / F.col("min_value")
            ),
        )
        .drop("duration")
    )


def clean_profile(profile_df: DataFrame) -> DataFrame:
    """Rename id -> account_id, null out the encoded missing-demographics value, parse dates."""
    is_missing = (
        (F.col("age") == MISSING_AGE_CODE)
        & F.col("gender").isNull()
        & F.col("credit_card_limit").isNull()
    )
    parsed_date = F.to_date(F.col("registered_on").cast("string"), "yyyyMMdd")

    cleaned = (
        profile_df.withColumnRenamed("id", "account_id")
        .withColumn("is_missing_demographics", is_missing)
        .withColumn("age", F.when(is_missing, None).otherwise(F.col("age")))
        .withColumn("registered_date", parsed_date)
        .drop("registered_on")
    )

    max_registered_date = cleaned.agg(F.max("registered_date")).first()[0]
    return cleaned.withColumn(
        "tenure_days", F.datediff(F.lit(max_registered_date), F.col("registered_date"))
    )


def clean_transactions(transactions_df: DataFrame) -> DataFrame:
    """Coalesce the two offer-id keys and flatten the ``value`` struct."""
    return (
        transactions_df.withColumn(
            "offer_id",
            F.coalesce(F.col("value.`offer id`"), F.col("value.offer_id")),
        )
        .withColumn("amount", F.col("value.amount"))
        .withColumn("reward", F.col("value.reward"))
        .withColumnRenamed("time_since_test_start", "time_since_test_start_days")
        .drop("value")
    )
