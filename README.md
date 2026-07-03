# 📦 Predictive SKU Viability & Churn Forecasting

An ML scoring engine that predicts, one month in advance, which SKUs are at risk of a catastrophic volume collapse at the micro-geographic level — enabling proactive product lifecycle management and smarter distribution strategy instead of reactive damage control.

**Stack:** Python · pandas · NumPy · scikit-learn (Random Forest) · XGBoost · Matplotlib

---

## The Problem

In FMCG (fast-moving consumer goods) distribution, revenue erosion often happens quietly: a SKU stops moving in a specific micro-market long before anyone at the head office notices. By the time a store delists it, the shelf space and the customer relationship are already gone.

Traditional BI dashboards are descriptive — they can only tell you a SKU has *already* died. This project reframes the question as a predictive, supervised machine learning problem: **which SKU × location combinations are about to crash next month**, while there's still time for a field rep or a targeted promotion to intervene.

## Approach

The engine runs a 10-month rolling window of transactional data through a "time machine" split — training on 9 months of behavioral features to predict a known 10th-month outcome, then sliding that same window forward by one month to forecast the true unknown future. A dual-model ensemble (Random Forest + XGBoost) scores every SKU × micro-location combination, and the two independent probabilities are averaged into a single consensus risk score.

```
Raw transactions
      │
      ▼
Geographic & channel mapping (branch → province → municipality → barangay)
      │
      ▼
Time-series windowing  (Months 1–9 = features │ Month 10 = known outcome)
      │
      ▼
Feature engineering  (9 behavioral / financial indicators per SKU × location)
      │
      ▼
Dual-model ensemble  (Random Forest + XGBoost, both class-imbalance corrected)
      │
      ▼
Consensus risk score → CRITICAL / WARNING / SAFE
      │
      ▼
Feature importance (explainability) + Excel export
```

## Feature Engineering

Nine engineered features translate raw transaction logs into signals a sales manager would actually recognize:

| Feature | Business question it answers |
|---|---|
| `Store_Count` | How widely distributed is this SKU right now? |
| `Purchase_Days` | How often does it actually sell? |
| `Days_Since_Last` | Is it going stale — or already stocked out? |
| `Coeff_of_Variation` | Is demand stable, or erratic and unreliable? |
| `Basket_Dominance` | Is this an anchor product in this location, or a niche also-ran? |
| `Promo_Hit_Rate` | How dependent is it on discounting to move? |
| `Avg_Discount_Value` | How deep a discount does it actually need? |
| `Custom_Trend_Score` | Is momentum accelerating, or quietly decaying? |

The **Custom Trend Score** is a purpose-built momentum indicator designed to catch a "slow death" before the final volume crash:

$$\text{Trend Score} = \frac{1}{2}\left(\frac{\text{Vol}_{3M}}{\text{Vol}_{6M}} + \frac{\text{Vol}_{3M}}{\text{Vol}_{9M}}\right)$$

A score above 1.0 signals accelerating momentum; a score below 1.0 flags deceleration months ahead of an actual sales collapse.

## Handling Class Imbalance

Dying SKUs are a minority class — most SKUs survive most months. Left uncorrected, both algorithms would default to predicting "safe" for everything and still post high raw accuracy while silently missing every real crash. Both models are explicitly corrected for this:

- **Random Forest** → `class_weight='balanced'`
- **XGBoost** → a dynamic `scale_pos_weight` computed from the training set's actual imbalance ratio

This forces both models to pay a real penalty for false negatives — missed crashes — the error that actually costs the business money.

## Risk Classification

The two models' independent probabilities are averaged into a `Consensus_Risk_Prob` and bucketed into three action tiers:

| Tier | Threshold | Action |
|---|---|---|
| 🔴 **CRITICAL RISK** | ≥ 75% | Both models agree with high confidence — immediate localized intervention |
| 🟠 **WARNING** | 50–74% | Early signal — monitor closely, consider light trade support |
| 🟢 **SAFE** | < 50% | Healthy distribution and momentum |

## Explainability

Alongside the risk score, the engine exports XGBoost feature importances so the output tells a business story, not just a probability. If `Store_Count` and `Promo_Hit_Rate` dominate the importance ranking, that's a direct, quantified argument for prioritizing shelf placement and trade discounts over other levers like price cuts.

## Repository Contents

| File | Description |
|---|---|
| `Predictive_SKU_Viability_Churn_Forecasting.ipynb` | End-to-end, runnable Google Colab notebook — synthetic data generation → feature engineering → modeling → explainability → export, with markdown commentary at every step |
| `Methodology_Predictive_SKU_Health_Risk_Assessment_Engine.md` | Deeper write-up of the design decisions, formulas, and business logic behind the engine |

## A Note on Data

This repository was built to showcase a system originally developed for a real FMCG distribution business, running against a live production data warehouse. To respect that employer's NDA, **no real company data appears anywhere in this repository.** The notebook instead generates a synthetic dataset that mirrors the *statistical shape* of the real data — realistic seasonality, promo behavior, and a deliberate mix of stable, growing, volatile, and dying SKU/location combinations — so the model has genuine signal to learn from. The pipeline architecture, feature formulas, modeling approach, and business logic are unchanged from the production version.

## Running It

1. Open `Predictive_SKU_Viability_Churn_Forecasting.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run all cells top to bottom — no external database, credentials, or setup required. Synthetic data is generated in-notebook.
3. Inspect the exported `Predictive_SKU_Health_Portfolio_Demo.xlsx` for the scored predictions and feature-driver output.

## Potential Next Steps

- Hyperparameter tuning via cross-validated search rather than fixed tree depths
- SHAP values for row-level (not just global) explainability
- Rolling backtests across multiple historical month-windows to validate seasonal stability
- A lightweight monitoring layer to catch feature drift as the SKU mix evolves over time

---

*Built and maintained as a personal portfolio project.*
