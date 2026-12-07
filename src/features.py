"""Shared feature building for the churn model (imported by Part B and by copilot.py).

The churn features use only information known on or before 2026-03-31. The two leakage columns
(closure_request_logged, next_cycle_recharge_inr) are deliberately NOT in CHURN_FEATURES."""
import numpy as np
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-03-31")
TARGET = "churned"
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
CHURN_FEATURES = NUMERIC + CATEGORICAL
LEAKAGE = ["closure_request_logged", "next_cycle_recharge_inr"]      # never churn features

SPEND_TARGET = "next_cycle_recharge_inr"                             # allowed as the Part C target only
SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
                  "sports_hours_per_week", "channels_watched", "support_calls_90d"]


def recharge_features(recharges, snapshot=SNAPSHOT):
    """Per-subscriber n_success_6m, n_failed_6m and recency_days from clean recharges dated on or before snapshot."""
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= snapshot]
    succ = r[r["status"] == "success"]
    out = pd.DataFrame({
        "n_success_6m": succ.groupby("subscriber_id").size(),
        "n_failed_6m": r[r["status"] == "failed"].groupby("subscriber_id").size(),
        "last_success": succ.groupby("subscriber_id")["recharge_date"].max(),
    })
    out["recency_days"] = (snapshot - out["last_success"]).dt.days.astype(float)
    return out.drop(columns="last_success")


def build_feature_table(subscribers, recharges, snapshot=SNAPSHOT):
    """Join the three recharge features to the subscriber rows. No recharge rows -> counts 0, recency missing."""
    feats = recharge_features(recharges, snapshot)
    df = subscribers.merge(feats, left_on="subscriber_id", right_index=True, how="left")
    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    df = df.replace({None: np.nan})       # SQLite NULL / Python None must become NaN, never a category
    for c in CATEGORICAL:
        df[c] = df[c].astype(object)
    return df
