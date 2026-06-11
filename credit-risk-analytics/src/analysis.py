"""Credit risk portfolio analysis.

Produces:
  reports/*.png        — publication-quality charts
  reports/findings.md  — auto-generated analyst findings report
Run after src/generate_data.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "loan_portfolio.csv"
REPORTS = ROOT / "reports"

plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "font.size": 10,
})
BLUE, RED, GREY = "#1f6feb", "#d1242f", "#8b949e"


def load() -> pd.DataFrame:
    if not DATA.exists():
        raise SystemExit("Run `python src/generate_data.py` first.")
    return pd.read_csv(DATA)


# ---------------------------------------------------------------- analyses
def default_rate_by_grade(df: pd.DataFrame) -> pd.Series:
    rates = df.groupby("grade")["defaulted"].mean().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    rates.mul(100).plot.bar(ax=ax, color=BLUE, edgecolor="white")
    ax.set_title("Default Rate by Credit Grade")
    ax.set_ylabel("Default rate (%)")
    ax.set_xlabel("Grade")
    ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=2)
    fig.tight_layout()
    fig.savefig(REPORTS / "default_rate_by_grade.png")
    plt.close(fig)
    return rates


def vintage_analysis(df: pd.DataFrame) -> pd.Series:
    vint = df.groupby("origination_year")["defaulted"].mean()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(vint.index, vint.values * 100, marker="o", color=BLUE, lw=2)
    avg = df["defaulted"].mean() * 100
    ax.axhline(avg, color=GREY, ls="--", lw=1, label=f"Portfolio avg {avg:.1f}%")
    for yr in (2020, 2024):
        if yr in vint.index:
            ax.annotate("stress vintage", (yr, vint[yr] * 100),
                        textcoords="offset points", xytext=(0, 10),
                        ha="center", color=RED, fontsize=9)
    ax.set_title("Vintage Analysis — Default Rate by Origination Year")
    ax.set_ylabel("Default rate (%)")
    ax.set_xlabel("Origination year")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "vintage_default_rates.png")
    plt.close(fig)
    return vint


def risk_segmentation(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["score_band"] = pd.cut(df["credit_score"],
                              [0, 620, 660, 700, 740, 900],
                              labels=["<620", "620-659", "660-699", "700-739", "740+"])
    df["dti_band"] = pd.cut(df["dti"], [0, 15, 25, 35, 100],
                            labels=["<15", "15-25", "25-35", "35+"])
    pivot = df.pivot_table(index="score_band", columns="dti_band",
                           values="defaulted", aggfunc="mean", observed=True) * 100

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    im = ax.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.1f}%", ha="center", va="center", fontsize=9)
    ax.set_title("Default Rate Heatmap — Credit Score × DTI")
    ax.set_xlabel("Debt-to-income band (%)")
    ax.set_ylabel("Credit score band")
    fig.colorbar(im, label="Default rate (%)")
    fig.tight_layout()
    fig.savefig(REPORTS / "risk_segmentation_heatmap.png")
    plt.close(fig)
    return pivot


def expected_loss(df: pd.DataFrame) -> pd.DataFrame:
    """Expected-loss view by grade: PD x LGD x EAD."""
    g = df.groupby("grade").agg(
        n_loans=("loan_id", "count"),
        exposure=("loan_amount", "sum"),
        pd_observed=("defaulted", "mean"),
        total_loss=("loss_amount", "sum"),
    )
    defaults = df[df["defaulted"] == 1]
    g["lgd_observed"] = (defaults.groupby("grade")
                         .apply(lambda x: x["loss_amount"].sum() / x["loan_amount"].sum(),
                                include_groups=False))
    g["expected_loss"] = g["pd_observed"] * g["lgd_observed"] * g["exposure"]
    g["loss_rate_bps"] = g["total_loss"] / g["exposure"] * 10000

    fig, ax = plt.subplots(figsize=(7, 4))
    (g["total_loss"] / 1e6).plot.bar(ax=ax, color=RED, edgecolor="white")
    ax.set_title("Realized Credit Losses by Grade ($M)")
    ax.set_ylabel("Losses ($M)")
    ax.bar_label(ax.containers[0], fmt="$%.1fM", padding=2)
    fig.tight_layout()
    fig.savefig(REPORTS / "losses_by_grade.png")
    plt.close(fig)
    return g


def concentration(df: pd.DataFrame) -> pd.DataFrame:
    by_purpose = df.groupby("purpose").agg(
        exposure=("loan_amount", "sum"), default_rate=("defaulted", "mean")
    ).sort_values("exposure", ascending=False)

    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(by_purpose))
    ax1.bar(x, by_purpose["exposure"] / 1e6, color=BLUE, alpha=0.85, label="Exposure ($M)")
    ax1.set_ylabel("Exposure ($M)", color=BLUE)
    ax1.set_xticks(x, by_purpose.index, rotation=30, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, by_purpose["default_rate"] * 100, color=RED, marker="o", label="Default rate (%)")
    ax2.set_ylabel("Default rate (%)", color=RED)
    ax2.spines.right.set_visible(True)
    ax1.set_title("Portfolio Concentration & Risk by Loan Purpose")
    fig.tight_layout()
    fig.savefig(REPORTS / "concentration_by_purpose.png")
    plt.close(fig)
    return by_purpose


# ---------------------------------------------------------------- report
def write_findings(df, grade_rates, vint, pivot, el, conc) -> None:
    worst_vintage = vint.idxmax()
    riskiest_purpose = conc["default_rate"].idxmax()
    total_loss = df["loss_amount"].sum()
    md = f"""# Credit Risk Portfolio — Analyst Findings

*Auto-generated by `src/analysis.py` on a synthetic portfolio of {len(df):,} loans
(${df['loan_amount'].sum()/1e6:,.0f}M originated, {df['origination_year'].min()}–{df['origination_year'].max()} vintages).*

## Key findings

1. **Risk is steeply tiered by grade.** Default rates rise from
   {grade_rates['A']:.1%} (Grade A) to {grade_rates['E']:.1%} (Grade E) — a
   {grade_rates['E']/grade_rates['A']:.0f}x spread, confirming grade as the
   primary risk driver.

2. **The {worst_vintage} vintage underperforms** at {vint.max():.1%} defaults vs a
   portfolio average of {df['defaulted'].mean():.1%}. Loans originated in stress
   years warrant tighter monitoring and potentially higher loss reserves.

3. **Score × DTI interaction matters.** Sub-620 borrowers with DTI > 35%
   default at {pivot.loc['<620', '35+']:.1f}% — roughly
   {pivot.loc['<620', '35+'] / pivot.loc['740+', '<15']:.0f}x the rate of prime,
   low-DTI borrowers ({pivot.loc['740+', '<15']:.1f}%). Underwriting cutoffs
   should consider the joint distribution, not each factor in isolation.

4. **{riskiest_purpose.replace('_', ' ').title()} loans are the riskiest segment**
   ({conc.loc[riskiest_purpose, 'default_rate']:.1%} default rate), while
   the portfolio remains concentrated in
   {conc.index[0].replace('_', ' ')} (${conc['exposure'].iloc[0]/1e6:.0f}M exposure).

5. **Cumulative realized losses total ${total_loss/1e6:.1f}M**
   ({total_loss/df['loan_amount'].sum()*10000:.0f} bps of originations), with
   Grade D–E loans driving {df[df['grade'].isin(['D','E'])]['loss_amount'].sum()/total_loss:.0%}
   of all losses despite being {len(df[df['grade'].isin(['D','E'])])/len(df):.0%} of loans.

## Recommendations

- Reprice or restrict Grade E originations; current coupons under-compensate for observed loss rates.
- Add a joint score-DTI overlay rule (decline `<620 score AND >35% DTI`).
- Increase reserve coverage for the {worst_vintage} vintage cohort.
- Review small-business segment pricing given elevated default rates.

## Charts

![Default rate by grade](default_rate_by_grade.png)
![Vintage analysis](vintage_default_rates.png)
![Risk heatmap](risk_segmentation_heatmap.png)
![Losses by grade](losses_by_grade.png)
![Concentration](concentration_by_purpose.png)
"""
    (REPORTS / "findings.md").write_text(md)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    df = load()
    grade_rates = default_rate_by_grade(df)
    vint = vintage_analysis(df)
    pivot = risk_segmentation(df)
    el = expected_loss(df)
    conc = concentration(df)
    write_findings(df, grade_rates, vint, pivot, el, conc)

    print("Analysis complete. Outputs in reports/:")
    for p in sorted(REPORTS.iterdir()):
        print("  ", p.name)
    print("\nExpected loss table by grade:")
    print(el.round(3).to_string())


if __name__ == "__main__":
    main()
