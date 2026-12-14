# Literature review protocol (do this *before* finalising the gap statement)

**Databases:** IEEE Xplore, Scopus, Google Scholar, ACM DL. **Years:** 2015–2026 plus seminal older papers.

**Search strings (run each, log date + #hits):**
1. ("customer churn" OR "churn prediction") AND ("profit" OR "cost-sensitive" OR "expected maximum profit" OR "lifetime value")
2. ("churn") AND ("calibration" OR "calibrated probabilities" OR "reliability")
3. ("churn") AND ("concept drift" OR "data drift" OR "retraining" OR "model monitoring" OR "MLOps")
4. ("churn") AND ("SHAP" OR "explainable" OR "interpretable") AND ("retention" OR "action")
5. ("churn") AND ("fairness" OR "bias") 
6. ("uplift modeling" OR "uplift modelling") AND ("retention" OR "churn")

**Inclusion:** peer-reviewed, tabular churn/retention, reports an evaluation. **Exclude:** pure deep-learning-for-sequences with no cost analysis (note but don't compare).

**Must-read seeds (verify details yourself; do not cite from memory):** Verbraken, Verbeke & Baesens — profit-driven churn evaluation (EMP, IEEE TKDE 2013);
Nadeau & Bengio — inference for generalisation error (2003); Lundberg & Lee — SHAP (2017); Niculescu-Mizil & Caruana — predicting good probabilities (2005);
Gama et al. — survey on concept drift adaptation (2014); Demšar — statistical comparisons of classifiers (2006).

**Gap matrix (fill one row per paper, 25–40 papers):**
| Paper | Dataset(s) | Models | Metric (acc/AUC/profit) | Cost-aware? | Calibrated? | Drift/retraining? | Explainable? | Notes |
|---|---|---|---|---|---|---|---|---|
Your claimed novelty = the empty cells in the columns of *your* combination. If a paper already fills them, narrow the claim.
