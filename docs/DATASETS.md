# Datasets: what they are, how they were verified, what to be careful about

All files are downloaded by `python scripts/download_data.py`, which checks **row/column counts, churn rate and (where two independent mirrors
agreed) an MD5 checksum**, and writes `data/DATA_MANIFEST.json`. A file that fails verification must not be used for reported results.

| Key | Rows | Used for | Source | Provenance / honest caveat |
|---|---|---|---|---|
| `telco` | 7,043 (26.5 % churn) | classification CV, survival (tenure = duration), dashboard demo | IBM sample data set | IBM publishes it as a *sample* data set. Treat as a public benchmark, not documented operational data. |
| `bank` | 10,000 (20.4 % churn) | classification CV, fairness (Gender, Geography) | Kaggle "Churn Modelling" (2 mirrors, identical MD5) | Origin undocumented; widely used; some practitioners suspect it is simulated. Say "public benchmark". |
| `orange` | 3,333 = 2,666 + 667 (14.5 %) | classification CV | BigML/Orange telecom churn (80 % + 20 % files, no overlap) | Origin undocumented; small. |
| `cell2cell` | 71,047 | (a) CV on the 31,047-row **natural holdout** (1.96 % churn); (b) **deployment protocol**: train on the 40,000 oversampled rows (50 % churn) -> test on the natural holdout | Duke Univ. / Teradata Center for CRM (anonymised US wireless carrier). Second mirror agrees on every customer & label | The most clearly *real operational* data here. **Never pool the two samples**: the 29 % pooled churn rate is an artefact of oversampling. |
| `retail` | 541,909 transaction lines -> 397,884 clean sales lines, 4,372 customers, 2010-12-01..2011-12-09 | **time-stamped** churn (no purchase in next 90 d), **CLV vs actual spend**, **real drift**, forward-chaining evaluation | UCI Online Retail (UK gift retailer) | Real transactions, but one year only (strong December seasonality) and mostly wholesale customers. Churn is *derived*, not recorded. |

Candidates **excluded** on purpose: a 440k-row "customer churn" CSV (56.7 % churn, perfectly clean schema, no documented origin) - could not verify it is real,
so it is not used. KKBox/WSDM-2018 is real and huge but cannot be downloaded from the authoring environment; the DuckDB pipeline for it is tested on a
schema-compatible sample only (`scripts/build_kkbox.py`).

## Design decisions that matter for correctness
* **No label leakage in retail:** features use only transactions before the snapshot date, labels only the next 90 days; a snapshot is usable for training at date S only if snapshot + 90 d <= S (`churn.retail.usable_for_training`, unit-tested).
* **Cell2Cell base rate:** probabilities from the oversampled sample are corrected with the prior-shift formula before profit decisions (`churn.calibration.prior_shift`). Without it the same models lose money (see results).
* **CLV:** Telco/Bank/Orange/Cell2Cell use a *revenue proxy rescaled to mean 200* (an assumption); Telco additionally has a survival-model CLV; Retail uses a model of real spend (`margin 30 % x 4 x predicted 90-day spend if retained`). Costs/acceptance (gamma 0.3, offer 10, contact 1) are placeholders; see the sensitivity analysis.
* **Retention effect is assumed, not observed:** none of these datasets contains a randomised retention campaign. Profit numbers therefore depend on the assumed acceptance rate gamma. Uplift results exist only in the (synthetic) simulator.
