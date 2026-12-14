# Working title
**Profit-Driven Churn Decisioning on Real Data: Calibrated Customer-Specific Thresholds, Base-Rate Correction and Lifetime-Value Models**

## Contributions that the real data actually support (claim only these)
1. **Profit-based decision rules >> accuracy-based rules** across five real datasets (F1-threshold significantly worse on Bank p=0.006, Telco p=0.031).
2. **A closed-form, customer-specific Bayes threshold** matches a validation-tuned global profit threshold (better on Telco, tie on Retail, worse on Orange) *without tuning*. Do **not** claim uniform superiority.
3. **Base-rate (prior-shift) correction is essential** when models are trained on re-sampled data: real Cell2Cell protocol, ECE 0.43 -> 0.0003, losses of GBP 3.6-9.8/customer avoided.
4. **Real CLV evaluation** on Online Retail against actual next-90-day spend: ML (Tweedie / hurdle) modestly better than BG/NBD+Gamma-Gamma and naive (Spearman 0.535/0.527 vs 0.509/0.480); top-decile capture equal (~58 %).
5. **Real drift lessons:** PSI flags mechanically ageing features; static model matched or beat monthly retraining over 3 months.
6. **Survival formulation** removes the Telco tenure artefact (new-customer risk 81 % snapshot vs 15 % survival); Cox is as good as boosting on small data (C 0.863 vs 0.852).
Simulation-only (state clearly): uplift/DR-cutoff study, scale demo.

## Sections
I Introduction (gap from literature review; see LITERATURE_REVIEW_PROTOCOL.md) - II Related work - III Method (economic model, calibration, prior shift, strategies S1-S4/A1-A2, survival CLV) -
IV Data & protocol (docs/DATASETS.md; forward-chaining for retail; oversampled->natural for Cell2Cell; CV for others; Nadeau-Bengio + Holm) -
V Results (results/REAL_RESULTS.md tables; figures: fig_profit_strategies, fig_reliability, fig_sensitivity_*, fig_large_scale [simulation]) -
VI Discussion: negative results (S4 vs S3 mixed; static >= retrain; Cox >= boosting on Telco; calibration ablation A1 ~ S4) - VII Limitations (README list) - VIII Conclusion.

## Venue checklist
IEEE Xplore-indexed, genuine peer review, faculty co-author, IEEE two-column template, plagiarism check, public repo + `DATA_MANIFEST.json` + seeds for reproducibility.
