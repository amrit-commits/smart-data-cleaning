"""Generate a deliberately messy customer transactions dataset.

Known issues are *injected on purpose* so the pipeline can be validated against ground
truth (an `is_true_anomaly` column is written to a separate answer key file, never into
the dataset the pipeline sees).

Usage:
    python scripts/generate_sample_data.py --rows 5000 --out data/raw/messy_customers.csv
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_NAMES = ["Aarav", "Vivaan", "Aditya", "Ananya", "Diya", "Ishaan", "Kabir", "Meera",
               "Neha", "Rohan", "Riya", "Sanya", "Tanay", "Varun", "Zoya", "Priya",
               "Karan", "Nikhil", "Sneha", "Arjun"]
LAST_NAMES = ["Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Mehta",
              "Bose", "Chopra", "Malhotra", "Joshi", "Rao", "Sinha", "Kapoor"]
CITIES = ["Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Pune", "Kolkata", "Jaipur"]
PLANS = ["Basic", "Standard", "Premium", "Enterprise"]
CHANNELS = ["Web", "Mobile App", "Partner", "Retail Store"]
DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "company.co.in"]

TYPO_MAP = {"a": "@", "i": "1", "o": "0", "s": "5", "e": "3"}


def _typo(text: str, rng: random.Random) -> str:
    """Introduce a realistic human typo: swap, duplicate, drop or substitute a char."""
    if len(text) < 4:
        return text
    i = rng.randrange(1, len(text) - 1)
    mode = rng.choice(["swap", "double", "drop", "sub", "space"])
    if mode == "swap":
        return text[:i] + text[i + 1] + text[i] + text[i + 2:]
    if mode == "double":
        return text[:i] + text[i] * 2 + text[i:]
    if mode == "drop":
        return text[:i] + text[i + 1:]
    if mode == "space":
        return text[:i] + " " + text[i:]
    return text[:i] + TYPO_MAP.get(text[i].lower(), text[i]) + text[i + 1:]


def generate(rows: int = 5000, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    n_base = int(rows * 0.88)  # rest of the budget goes to duplicates

    first = [rng.choice(FIRST_NAMES) for _ in range(n_base)]
    last = [rng.choice(LAST_NAMES) for _ in range(n_base)]
    names = [f"{f} {l}" for f, l in zip(first, last)]
    emails = [
        f"{f.lower()}.{l.lower()}{rng.randint(1, 999)}@{rng.choice(DOMAINS)}"
        for f, l in zip(first, last)
    ]

    # ---- correlated latent structure --------------------------------------------------
    # Real customer tables are not columns of independent noise: spend follows plan tier
    # and tenure, ticket size is spend / transactions, satisfaction falls as support
    # tickets rise. Simulating that structure is what makes the KNN imputer measurable -
    # with independent columns no imputer can beat a plain mean fill.
    value_latent = np_rng.normal(0, 1, n_base)                     # customer "value" driver
    age = np.clip(np_rng.normal(38, 11, n_base), 19, 70).round().astype(int)

    tenure = np.clip(
        6 + 0.55 * (age - 19) + 9 * value_latent + np_rng.normal(0, 5, n_base), 1, 84
    ).round().astype(int)

    plan_index = np.clip(
        np.digitize(value_latent + np_rng.normal(0, 0.35, n_base), [-0.5, 0.5, 1.3]), 0, 3
    )
    plan = [PLANS[i] for i in plan_index]

    monthly_spend = np.round(
        np.clip(
            700
            + 950 * plan_index
            + 14 * tenure
            + 260 * value_latent
            + np_rng.normal(0, 180, n_base),
            120,
            None,
        ),
        2,
    )

    transactions = np.clip(
        np_rng.poisson(np.clip(monthly_spend / 320, 1, 45)), 1, None
    ).astype(int)
    avg_ticket = np.round(monthly_spend / transactions, 2)       # deterministic relation

    support_tickets = np.clip(
        np_rng.poisson(np.clip(3.2 - 0.55 * plan_index + 0.9 * (value_latent < -0.8), 0.2, 6)),
        0,
        None,
    ).astype(int)

    satisfaction = np.round(
        np.clip(
            9.3 - 0.52 * support_tickets + 0.28 * plan_index + np_rng.normal(0, 0.45, n_base),
            1,
            10,
        ),
        1,
    )

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST{100000 + i}" for i in range(n_base)],
            "full_name": names,
            "email": emails,
            "city": [rng.choice(CITIES) for _ in range(n_base)],
            "plan": plan,
            "signup_channel": [rng.choice(CHANNELS) for _ in range(n_base)],
            "age": age,
            "tenure_months": tenure,
            "monthly_spend": monthly_spend,
            "transactions": transactions,
            "avg_ticket_size": avg_ticket,
            "support_tickets": support_tickets,
            "satisfaction_score": satisfaction,
        }
    )
    df["is_true_anomaly"] = False

    # ---- 1. inject statistical anomalies ---------------------------------------------
    n_anom = int(n_base * 0.02)
    anom_idx = np_rng.choice(n_base, n_anom, replace=False)
    for i, idx in enumerate(anom_idx):
        kind = i % 4
        if kind == 0:                                   # absurd spend
            df.loc[idx, "monthly_spend"] = round(float(np_rng.uniform(40_000, 120_000)), 2)
            df.loc[idx, "avg_ticket_size"] = round(
                df.loc[idx, "monthly_spend"] / max(df.loc[idx, "transactions"], 1), 2)
        elif kind == 1:                                 # corrupted sentinel values
            df.loc[idx, "age"] = int(np_rng.choice([-1, 0, 999]))
            df.loc[idx, "satisfaction_score"] = float(np_rng.choice([-5.0, 99.0]))
        elif kind == 2:                                 # impossible transaction volume
            df.loc[idx, "transactions"] = int(np_rng.integers(400, 900))
            df.loc[idx, "avg_ticket_size"] = round(
                df.loc[idx, "monthly_spend"] / df.loc[idx, "transactions"], 2)
        else:                                           # churn-risk extreme
            df.loc[idx, "support_tickets"] = int(np_rng.integers(45, 90))
            df.loc[idx, "satisfaction_score"] = round(float(np_rng.uniform(0.5, 1.5)), 1)
        df.loc[idx, "is_true_anomaly"] = True

    # ---- 2. inject exact duplicates ---------------------------------------------------
    n_exact = int(rows * 0.05)
    exact = df.sample(n=n_exact, random_state=seed).copy()

    # ---- 3. inject fuzzy / near duplicates --------------------------------------------
    n_fuzzy = rows - n_base - n_exact
    fuzzy = df.sample(n=max(n_fuzzy, 0), random_state=seed + 1).copy()
    fuzzy["full_name"] = fuzzy["full_name"].map(lambda s: _typo(s, rng))
    fuzzy["email"] = fuzzy["email"].map(lambda s: _typo(s, rng))
    fuzzy["city"] = fuzzy["city"].map(lambda s: s.upper() if rng.random() < 0.5 else f" {s} ")
    jitter = np_rng.normal(0, 3, len(fuzzy))
    fuzzy["monthly_spend"] = (fuzzy["monthly_spend"] + jitter).round(2)

    messy = pd.concat([df, exact, fuzzy], ignore_index=True)
    messy = messy.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # ---- 4. inject missing values (MCAR-ish, higher rate on a few columns) -------------
    missing_rates = {
        "age": 0.08,
        "tenure_months": 0.06,
        "monthly_spend": 0.05,
        "satisfaction_score": 0.12,
        "avg_ticket_size": 0.07,
        "city": 0.04,
        "plan": 0.03,
        "support_tickets": 0.05,
    }
    for col, rate in missing_rates.items():
        mask = np_rng.random(len(messy)) < rate
        messy.loc[mask, col] = np.nan

    # ---- 5. inject formatting inconsistency ------------------------------------------
    dirty_mask = np_rng.random(len(messy)) < 0.05
    messy.loc[dirty_mask, "monthly_spend"] = messy.loc[dirty_mask, "monthly_spend"]  # numeric kept
    messy["email"] = messy["email"].map(
        lambda s: s.upper() if isinstance(s, str) and rng.random() < 0.06 else s
    )

    truth = messy.pop("is_true_anomaly").fillna(False)
    return messy, truth


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a messy sample dataset")
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/raw/messy_customers.csv")
    args = parser.parse_args()

    messy, truth = generate(args.rows, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    messy.to_csv(out, index=False)

    key = out.with_name(out.stem + "_answer_key.csv")
    truth.rename("is_true_anomaly").to_frame().to_csv(key, index=False)

    print(f"Wrote {out}  shape={messy.shape}")
    print(f"Wrote {key}  injected anomalies={int(truth.sum())}")
    print(f"Missing cells: {int(messy.isna().sum().sum())}")
    print(f"Exact duplicate rows (pandas check): {int(messy.duplicated().sum())}")


if __name__ == "__main__":
    main()
