# Before submitting: every sentence in the abstract must map to a file
- [ ] "Outperforms X by Y%"  → table2 + table3 (Holm p-values), on ALL datasets, not just the best one
- [ ] "Robust"               → sensitivity_summary.csv win-rates
- [ ] "Calibration helps"    → only if A1 vs S4 is significant on that dataset (it was NOT on Telco; say so)
- [ ] "Reduces retraining"   → drift_summary.csv, state drift is simulated
- [ ] CLV & cost assumptions stated with justification in Section IV
- [ ] Seeds, versions (`pip freeze`), commit hash, and repo link in the paper
- [ ] No synthetic-data number anywhere (`results/RUN_TAG.txt` must say REAL)
- [ ] Bank/Orange runs completed; limitations section written
