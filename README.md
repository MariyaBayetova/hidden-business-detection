# Hidden Commercial Activity Detection

ML framework to identify hidden entrepreneurs among consumer cardholders 
based on transactional behavior.

**Mastercard Data Quest 2026 (AIESEC × Mastercard) — 2nd place**  
Team Girls, Square Up · May 2026 · Astana, Kazakhstan

## Problem

Some individuals run a business through ordinary consumer cards 
(card_tier = Standard) without registering as a business. The goal: rank 
80,000 consumer cards by likelihood of hidden commercial activity, using 
only transaction behavior.

## Data

- 25K business cards (~3M transactions) — Class 1 benchmark
- 80K consumer cards (~10M transactions) — discovery pool
- Merchant reference (~2K merchants)
- Period: Oct 2025 – Mar 2026 (synthetic data)

*Data files are not included (synthetic, competition-owned).*

## Approach

Four methods compared on a multi-criteria scorecard:

| Method | Type | Role |
|---|---|---|
| **Stacking Ensemble** | Supervised | Primary model (winner, 0.922) |
| PU-Learning | Semi-supervised | Exploratory refinement |
| Isolation Forest | Unsupervised | Negative control |
| One-Class SVM | One-class | Jury-requested baseline |

**Stacking:** 5 base learners (LightGBM, XGBoost, CatBoost, Random Forest, 
Logistic Regression) + Logistic Regression meta-learner, 5-fold CV.

## Feature Engineering

49 features across 9 behavioral groups: Volume, Channel, Time, Geography, 
MCC profile, Merchant concentration, Amount patterns, Velocity, Composite.

`card_tier` excluded to prevent label leakage. Business MCC codes discovered 
data-driven.

## Key Findings

- **Channel (57%) + Time patterns (25%)** drive 82% of model decisions (SHAP)
- Top candidates verified against 13/13 business patterns
- Honest checks: AUC=1.0 confirmed as synthetic separability (not overfitting) 
  via permutation test, learning curve, train-test gap
- PU-Learning candidate count shown to be circular — reported openly
- 0% overlap with Isolation Forest proves hidden entrepreneurs ≠ anomalies

## Business Value

- Issuing bank: 370% outreach ROI (profit-maximizing budget)
- Mastercard: 3.3x network turnover on business vs consumer cards

## Run

```bash
pip install -r requirements.txt
jupyter notebook hidden_business_FULL_ensemble_final.ipynb
```

## 👑 Team: Girls, Square Up

* **Suleimenova Inkara** | *Team Leader*
* **Bayetova Mariya** | *Data Analyst / Tech Specialist / Business Thinker*
* **Nurmakhanova Aida** | *Visual Presenter*
* **Merey Qazbek** | *Visual Presenter*

