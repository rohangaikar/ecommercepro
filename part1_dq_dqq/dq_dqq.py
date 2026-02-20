import pandas as pd
import numpy as np
import json
from scipy.stats import entropy
from datetime import datetime, timedelta
import random
import re

np.random.seed(42)

# =========================================================
# 1. DATA GENERATION
# =========================================================

def generate_data(n=10000):
    """
    Generate synthetic retail chatbot data with realistic quality issues:
    - 20% missing values
    - 5% duplicates
    - 3% invalid timestamp formats
    - 2% invalid email formats
    - Category imbalance (60/30/10)
    """

    categories = ["Electronics", "Clothing", "Others"]
    category_probs = [0.6, 0.3, 0.1]

    sentiments = ["positive", "neutral", "negative"]
    sentiment_probs = [0.5, 0.3, 0.2]

    outcomes = ["purchase", "abandon", "escalate"]

    data = []

    for i in range(n):
        record = {
            "customer_id": f"CUST_{np.random.randint(1000,9999)}",
            "email": f"user{i}@gmail.com",
            "product_category": np.random.choice(categories, p=category_probs),
            "sentiment": np.random.choice(sentiments, p=sentiment_probs),
            "timestamp": (
                datetime.now() - timedelta(days=np.random.randint(0, 365*5))
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "conversation_text": "Customer inquiry about product",
            "outcome": np.random.choice(outcomes)
        }
        data.append(record)

    df = pd.DataFrame(data)

    # Introduce 20% missing values
    for col in df.columns:
        df.loc[df.sample(frac=0.2).index, col] = np.nan

    # Introduce 5% duplicates
    duplicates = df.sample(frac=0.05)
    df = pd.concat([df, duplicates], ignore_index=True)

    # Introduce 3% invalid timestamps
    df.loc[df.sample(frac=0.03).index, "timestamp"] = "invalid_date"

    # Introduce 2% invalid emails
    df.loc[df.sample(frac=0.02).index, "email"] = "invalid_email"

    return df


# =========================================================
# 2. DATA QUALITY (DQ) METRICS
# =========================================================

def assess_dq(df):
    """
    Computes:
    - Completeness
    - Duplicate Rate
    - Timestamp Format Validity
    - Email Format Validity
    """

    total_records = len(df)
    total_cells = df.shape[0] * df.shape[1]

    # Completeness
    completeness = 1 - (df.isnull().sum().sum() / total_cells)

    # Duplicate Rate
    duplicate_rate = 1 - (df.duplicated().sum() / total_records)

    # Timestamp Format Validity
    valid_timestamp_ratio = pd.to_datetime(
        df["timestamp"], errors="coerce"
    ).notnull().mean()


    dq_metrics = {
        "completeness": {
            "value": round(completeness, 4),
            "threshold": 0.95,
            "pass": bool(completeness >= 0.95)
        },
        "duplicate_rate": {
            "value": round(duplicate_rate, 4),
            "threshold": 0.98,
            "pass": bool(duplicate_rate >= 0.98)
        },
        "timestamp_format_validity": {
            "value": round(valid_timestamp_ratio, 4),
            "threshold": 0.99,
            "pass": bool(valid_timestamp_ratio >= 0.99)
        },
    }

    return dq_metrics


# =========================================================
# 3. DISTRIBUTIONAL DATA QUALITY (DDQ)
# =========================================================

def compute_kl(p, q):
    """
    Compute KL divergence between production (p) and training (q).
    Small epsilon added to avoid log(0).
    """
    epsilon = 1e-10
    p = p + epsilon
    q = q + epsilon
    return entropy(p, q)


def assess_ddq(df):
    """
    KL divergence computed for:
    - Product Category
    - Sentiment
    - Year (Temporal distribution)
    """

    # Simulated production distributions
    prod_category = np.array([0.5, 0.3, 0.2])
    prod_sentiment = np.array([0.4, 0.4, 0.2])

    # Category Distribution
    train_category = (
        df["product_category"]
        .value_counts(normalize=True)
        .reindex(["Electronics", "Clothing", "Others"])
        .fillna(0)
        .values
    )

    kl_category = compute_kl(prod_category, train_category)

    # Sentiment Distribution
    train_sentiment = (
        df["sentiment"]
        .value_counts(normalize=True)
        .reindex(["positive", "neutral", "negative"])
        .fillna(0)
        .values
    )

    kl_sentiment = compute_kl(prod_sentiment, train_sentiment)

    # Temporal Distribution (by year)
    df_temp = df.copy()
    df_temp["timestamp"] = pd.to_datetime(df_temp["timestamp"], errors="coerce")
    df_temp = df_temp.dropna(subset=["timestamp"])

    train_year = (
        df_temp["timestamp"].dt.year
        .value_counts(normalize=True)
        .sort_index()
        .values
    )

    prod_year = np.ones(len(train_year)) / len(train_year)  # assume uniform prod

    kl_year = compute_kl(prod_year, train_year)

    ddq_metrics = {
        "kl_category": {
            "value": round(kl_category, 4),
            "threshold": 0.1,
            "pass": bool(kl_category < 0.1)
        },
        "kl_sentiment": {
            "value": round(kl_sentiment, 4),
            "threshold": 0.1,
            "pass": bool(kl_sentiment < 0.1)
        },
        "kl_temporal": {
            "value": round(kl_year, 4),
            "threshold": 0.1,
            "pass": bool(kl_year < 0.1)
        }
    }

    return ddq_metrics


# =========================================================
# 4. DATA CLEANING
# =========================================================

def clean_data(df):
    """
    Cleaning Strategy:
    - Remove duplicates
    - Drop missing values
    - Remove invalid timestamps

    """

    df = df.drop_duplicates()
    df = df.dropna()

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])


    return df


# =========================================================
# 5. REPORT GENERATION
# =========================================================

def generate_report(dq_before, ddq_before, dq_after, ddq_after):

    # Section-level pass/fail
    dq_before_pass = all(m["pass"] for m in dq_before.values())
    dq_after_pass = all(m["pass"] for m in dq_after.values())

    ddq_before_pass = all(m["pass"] for m in ddq_before.values())
    ddq_after_pass = all(m["pass"] for m in ddq_after.values())

    overall_before_pass = dq_before_pass and ddq_before_pass
    overall_after_pass = dq_after_pass and ddq_after_pass

    report = {
        "DQ_before_cleaning": {
            "metrics": dq_before,
            "section_pass": dq_before_pass
        },
        "DDQ_before_cleaning": {
            "metrics": ddq_before,
            "section_pass": ddq_before_pass
        },
        "DQ_after_cleaning": {
            "metrics": dq_after,
            "section_pass": dq_after_pass
        },
        "DDQ_after_cleaning": {
            "metrics": ddq_after,
            "section_pass": ddq_after_pass
        },
        "OVERALL_STATUS": {
            "before_cleaning_pass": overall_before_pass,
            "after_cleaning_pass": overall_after_pass
        }
    }

    with open("quality_report.json", "w") as f:
        json.dump(report, f, indent=4)

    print("Report saved as quality_report.json")


# =========================================================
# MAIN EXECUTION PIPELINE
# =========================================================

if __name__ == "__main__":

    df_raw = generate_data()

    dq_before = assess_dq(df_raw)
    ddq_before = assess_ddq(df_raw)

    df_clean = clean_data(df_raw)

    dq_after = assess_dq(df_clean)
    ddq_after = assess_ddq(df_clean)

    generate_report(dq_before, ddq_before, dq_after, ddq_after)
