"""Generate a synthetic retail loan portfolio (~20k loans, 2019-2025 vintages).

Distributions are calibrated to loosely mimic real consumer lending patterns:
default risk increases with DTI, utilization, and prior delinquencies, and
decreases with income, credit score, and employment length.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

GRADES = ["A", "B", "C", "D", "E"]
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement",
            "auto", "small_business", "medical", "other"]
STATES = ["CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "NC", "NJ"]


def generate(n_loans: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    origination_year = rng.choice(range(2019, 2026), n_loans,
                                  p=[0.10, 0.11, 0.13, 0.15, 0.17, 0.18, 0.16])
    origination_month = rng.integers(1, 13, n_loans)

    credit_score = rng.normal(690, 55, n_loans).clip(540, 850).round()
    annual_income = np.exp(rng.normal(11.0, 0.45, n_loans)).clip(18000, 500000).round(-2)
    dti = rng.gamma(4, 5, n_loans).clip(2, 55).round(1)              # debt-to-income %
    revol_util = rng.beta(2, 3, n_loans) * 100                        # revolving utilization %
    emp_length = rng.integers(0, 26, n_loans)                         # years
    delinq_2yrs = rng.poisson(0.35, n_loans).clip(0, 10)

    loan_amount = (rng.gamma(3, 5000, n_loans).clip(1000, 40000) / 100).round() * 100
    term_months = rng.choice([36, 60], n_loans, p=[0.7, 0.3])

    # Grade assignment driven mostly by credit score
    score_pct = (credit_score - 540) / (850 - 540)
    grade_idx = np.clip(((1 - score_pct) * 5 + rng.normal(0, 0.6, n_loans)).astype(int), 0, 4)
    grade = np.array(GRADES)[grade_idx]
    interest_rate = np.round(6.5 + grade_idx * 4.2 + rng.normal(0, 0.8, n_loans), 2)

    purpose = rng.choice(PURPOSES, n_loans,
                         p=[0.38, 0.22, 0.10, 0.08, 0.07, 0.06, 0.09])
    state = rng.choice(STATES, n_loans)

    # Default probability (synthetic ground truth)
    logit = (
        -3.4
        - 1.8 * score_pct
        + 0.030 * dti
        + 0.010 * revol_util
        + 0.28 * delinq_2yrs
        - 0.015 * emp_length
        + 0.25 * (purpose == "small_business")
        + 0.15 * (term_months == 60)
        + 0.000004 * loan_amount
        - 0.000002 * annual_income
        + 0.20 * np.isin(origination_year, [2020, 2024])   # stress vintages
        + rng.normal(0, 0.35, n_loans)
    )
    pd_true = 1 / (1 + np.exp(-logit))
    defaulted = (rng.random(n_loans) < pd_true).astype(int)

    # Loss given default ~ Beta, recovery varies
    lgd = np.where(defaulted, rng.beta(5, 3, n_loans), np.nan)
    loss_amount = np.where(defaulted, (loan_amount * lgd).round(2), 0.0)

    df = pd.DataFrame({
        "loan_id": [f"L{i:07d}" for i in range(n_loans)],
        "origination_year": origination_year,
        "origination_month": origination_month,
        "grade": grade,
        "purpose": purpose,
        "state": state,
        "loan_amount": loan_amount,
        "term_months": term_months,
        "interest_rate": interest_rate,
        "credit_score": credit_score.astype(int),
        "annual_income": annual_income,
        "dti": dti,
        "revol_util": revol_util.round(1),
        "emp_length_years": emp_length,
        "delinq_2yrs": delinq_2yrs,
        "defaulted": defaulted,
        "loss_amount": loss_amount,
    })
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-loans", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    df = generate(args.n_loans, args.seed)
    out = DATA_DIR / "loan_portfolio.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} loans to {out}")
    print(f"Portfolio default rate: {df['defaulted'].mean():.2%}")
    print(f"Total originated: ${df['loan_amount'].sum():,.0f}")


if __name__ == "__main__":
    main()
