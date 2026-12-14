# How customer lifetime value (CLV) is predicted here

**CLV = the money a customer is still expected to bring in, over a fixed horizon (24 months), in today's dollars.**
It is *not* "monthly charges × 12". Two customers paying $80 a month are worth very different amounts if one is likely to leave
next month and the other will stay for years. So we first predict **how long** each customer will stay.

## Step 1 – predict *when* a customer leaves (survival analysis)
For every customer-month in history we ask one question: *"The customer was active at the start of this month – did they leave during it?"*
A LightGBM classifier learns this monthly leaving chance, the **hazard** `h(t | customer)`, from features such as contract, services, price.
Customers who have not left yet are not discarded: they simply contribute "stayed" months (this is called *censoring*, and it is why
survival analysis is the right tool; ordinary classification on this data is biased - see "tenure artefact" below).

## Step 2 – turn monthly risks into a survival curve
`S(k) = (1 - h(1)) × (1 - h(2)) × … × (1 - h(k))` = probability the customer is still active after `k` months.
For a customer who has already stayed `s` months we use hazards from month `s+1` on (conditional survival), so tenured customers are not penalised for early-life risk.

## Step 3 – add up expected, discounted margin
`CLV = margin × Σ_{k=1..24} S(k-1) × (1 + r)^-(k-1)`
* `margin` = monthly revenue × margin rate (Telco: 30 %).  * `r` = monthly discount (1 %).  * Month `k` is paid only if the customer is alive at its start, hence `S(k-1)`.

### Worked example (made-up round numbers)
Margin $20/month, survival 100 %, 95 %, 90 %, 85 % … for months 1, 2, 3, 4 … → expected paying months over 24 months ≈ 17.5 →
CLV ≈ 20 × 17.5 × (≈0.9 discount effect) ≈ **$315**. A flight-risk customer with survival 100 %, 70 %, 50 %, 35 % … → ≈ 5 paying months → CLV ≈ **$95**, though both pay $20/month.

## Step 4 – use it to decide
An offer is worth sending if its probability-weighted benefit exceeds its cost:
`send if  p_leave > (c + d) / (γ·(CLV − d) + d)`   (c = contact cost, d = offer cost, γ = share of leavers an offer saves).
Higher CLV => lower break-even risk => we are willing to chase valuable customers harder. With uplift modelling (src/churn/uplift.py) `γ·p` is replaced by a *learned*, customer-specific effect `ΔCLV = CLV(with offer) − CLV(without)`.

## What to trust, what to question
| Item | Status |
|---|---|
| Survival curve shape / ranking of customers | **Learned from data.** Telco CV C-index 0.85 (Cox baseline 0.86). In simulation, predicted CLV matches ground truth across all deciles. |
| Margin rate (30 %), horizon (24 mo), discount (1 %/mo) | **Business assumptions** - not learned. Change in `SURVIVAL_SPECS` (src/churn/survival.py). |
| Offer cost d, contact cost c, acceptance γ | **Placeholders** (10 / 1 / 0.3). Set from real campaign costs; sensitivity analysis shows how conclusions move. |
| Long horizons (> 36-48 mo on Telco) | Survival is **over-pessimistic** beyond ~3 years (data thins out): predicted S(36)=0.70 vs Kaplan-Meier 0.75. Keep the 24-month horizon. |
| Tenure artefact | In Telco, `tenure` of a churner is *when they left*, so snapshot classifiers read "short tenure ⇒ churn" (81 % risk for a brand-new customer vs 15 % from survival). Survival handles this correctly; dropping tenure/TotalCharges from the classifier costs only 0.024 AUC (0.844→0.820). |
