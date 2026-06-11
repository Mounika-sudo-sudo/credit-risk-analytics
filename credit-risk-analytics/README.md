# 💳 Credit Risk Portfolio Analytics

End-to-end **credit risk analysis** of a synthetic retail loan portfolio
(20,000 loans, $300M+ originated, 2019–2025 vintages) — the kind of analysis a
bank's portfolio risk team runs every quarter.

**Skills demonstrated:** pandas EDA · risk segmentation · vintage analysis ·
expected loss (PD × LGD × EAD) · SQL (CTEs, window functions) · data
visualization · executive communication.

## Business questions answered

1. How does default risk vary across credit grades and underwriting factors?
2. Which origination vintages are underperforming and need higher reserves?
3. Where do credit score and DTI *interact* to create outsized risk?
4. Which loan purposes drive losses, and where is the portfolio concentrated?
5. What are realized and expected losses by segment?

## Key findings (auto-generated — see [reports/findings.md](reports/findings.md))

- Default rates show a steep **~9x spread from Grade A to Grade E**
- **2020 and 2024 vintages** underperform the portfolio average — stress cohorts
- Sub-620 score + DTI>35% borrowers default at multiples of prime borrowers —
  underwriting should use **joint cutoffs**, not single-factor rules
- Grade D–E loans drive the **majority of realized losses** despite being a
  minority of the book

![Default rate by grade](reports/default_rate_by_grade.png)
![Vintage analysis](reports/vintage_default_rates.png)
![Risk heatmap](reports/risk_segmentation_heatmap.png)

## Quickstart

```bash
pip install -r requirements.txt

python src/generate_data.py     # build the synthetic portfolio
python src/analysis.py          # charts + findings report -> reports/
python src/run_sql.py           # run the SQL analysis suite
```

## Project structure

```
credit-risk-analytics/
├── src/
│   ├── generate_data.py   # Synthetic loan portfolio generator
│   ├── analysis.py        # Full pandas/matplotlib analysis
│   └── run_sql.py         # Executes the SQL suite against SQLite
├── sql/queries.sql        # 5 analysis queries (CTEs, window functions)
├── reports/               # Charts (PNG) + findings.md
└── data/                  # Generated portfolio CSV (gitignored)
```

## Methodology notes

- **Vintage analysis** compares default rates by origination year against the
  portfolio average to isolate underwriting-era effects.
- **Expected loss** follows the standard `EL = PD × LGD × EAD` decomposition,
  with PD and LGD observed empirically per grade.
- **Segmentation heatmap** examines the joint distribution of credit score and
  DTI — the interaction term most single-variable cutoff policies miss.
- All data is synthetic and generated with documented assumptions in
  `src/generate_data.py`; no real borrower data is used.

## License

MIT
