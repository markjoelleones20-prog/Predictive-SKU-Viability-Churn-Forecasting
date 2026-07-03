# 📦 Predictive SKU Viability & Churn Forecasting

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1gC8ItUyzaUBr5Vk-7uqpAI_dAT6431NB?usp=sharing)
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-016835?logo=xgboost&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An AI-powered risk-scoring pipeline that predicts, one month in advance, which SKUs are about to suffer a catastrophic volume collapse at the micro-geographic level — by cross-evaluating each SKU across nine behavioral and financial signals through a dual-model ensemble of **Random Forest** and **XGBoost**. The system surfaces both a consensus risk score and a transparent breakdown of *why* each SKU is at risk, so field sales and trade marketing can intervene before a delisting happens.

> **Note:** All data in this repository is synthetically generated to replicate real-world FMCG distribution sales patterns. No proprietary or confidential data is used.

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [AI & ML Architecture](#-ai--ml-architecture)
- [Feature Engineering & Risk Signal Framework](#-feature-engineering--risk-signal-framework)
- [Ensemble Consensus & Risk Classification](#-ensemble-consensus--risk-classification)
- [Pipeline Architecture](#-pipeline-architecture)
- [Methodology](#-methodology)
- [Outputs](#-outputs)
- [Tech Stack](#-tech-stack)
- [How to Run](#-how-to-run)

---

## 📌 Problem Statement

In FMCG (fast-moving consumer goods) distribution, revenue erosion often happens quietly: a SKU stops moving in a specific micro-market — down to the Barangay (village) level — long before anyone at the head office notices. By the time a store formally delists it, the shelf space and the customer relationship are already gone.

Traditional BI dashboards are purely descriptive — they can only report that a SKU has *already* died. This pipeline reframes the question as a supervised machine learning problem: **which SKU × location combinations are about to crash next month**, while there's still time for a field rep or a targeted promotion to intervene — and *which specific business levers* are driving that risk.

---

## 🤖 AI & ML Architecture

### Model 1 — Random Forest Classifier

A bagging ensemble of independent decision trees, used as the stable, outlier-resistant baseline of the two-model system.

**Configuration:**

```python
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=7,
    random_state=42,
    class_weight='balanced'
)
```

| Parameter | Value | Rationale |
|---|---|---|
| `n_estimators=100` | 100 independent trees | Enough trees to stabilize variance without excessive training cost |
| `max_depth=7` | Capped tree depth | Prevents individual trees from overfitting to noisy monthly volume swings |
| `class_weight='balanced'` | Inverse-frequency class weighting | Forces the model to penalize missed "at risk" SKUs rather than defaulting to "safe" |

### Model 2 — XGBoost Classifier

A sequential gradient-boosting algorithm where each new tree is trained specifically to correct the errors of the previous tree — mathematically hunting down the hardest-to-classify SKUs.

**Configuration:**

```python
xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    scale_pos_weight=scale_pos,
    eval_metric='auc'
)
```

| Parameter | Value | Rationale |
|---|---|---|
| `max_depth=5` | Shallower than Random Forest | Boosting compounds error correction across trees, so shallower individual trees resist overfitting |
| `learning_rate=0.1` | Conservative step size | Smooths convergence across boosting rounds |
| `scale_pos_weight` | Computed dynamically per run | Rebalances the loss function to the *actual* observed ratio of safe-to-at-risk SKUs in that training set |

**Why an ensemble of both, instead of picking one?**

| Model | Strength | Weakness |
|---|---|---|
| Random Forest | Highly resistant to outliers and noisy months; stable across runs | Can underfit sharp, sudden decline patterns |
| XGBoost | Aggressively hunts down hard-to-classify edge cases; typically stronger raw performance | More sensitive to hyperparameters and can overfit small samples |
| **Ensemble (averaged)** | **Cancels out each model's individual blind spots; single defensible score for the business** | Slightly more compute than a single model — negligible at this data scale |

---

## 🔍 Feature Engineering & Risk Signal Framework

Nine engineered features are computed **per SKU, per Barangay**, grouped into four signal categories that together let the model reason about momentum, volatility, and promotional dependency — not just raw volume.

### Signal 1 — Base Health Metrics

| Feature | Description |
|---|---|
| `Store_Count` | Unique stores purchasing the SKU (distribution breadth) |
| `Purchase_Days` | Unique days with a transaction (purchase frequency) |
| `Days_Since_Last` | Days since the last transaction, measured against the window's end date (stock-out / fading-interest signal) |

### Signal 2 — Volatility & Dominance

**Coefficient of Variation** — monthly volume stability:

```
CV = StdDev(monthly volume) / Mean(monthly volume)
```

High scores indicate erratic, unreliable sales that are harder to forecast and easier for a competitor to displace.

**Basket Dominance** — the SKU's share of total volume moved in its Barangay:

```
Basket_Dominance = SKU_Volume / Total_Barangay_Volume
```

Differentiates a localized "anchor" SKU from a niche, low-impact one — an anchor SKU dying is a materially bigger loss than a niche one.

### Signal 3 — Promotional Sensitivity

| Feature | Description |
|---|---|
| `Promo_Hit_Rate` | Percentage of transactions that used a discount scheme |
| `Avg_Discount_Value` | Mean discount depth across promo-only transactions |

Together these teach the model how *dependent* a SKU is on discounting to keep moving — a high hit rate with a shrinking discount value is an early warning sign in itself.

### Signal 4 — Custom Trajectory (Trend Score)

```
Trend Score = ( (Vol_3M / Vol_6M) + (Vol_3M / Vol_9M) ) / 2.0
```

Compares recent 3-month volume against both the 6-month and 9-month baselines. A score **> 1.0** indicates accelerating momentum; a score **< 1.0** flags dangerous deceleration — allowing the model to detect a *slow death* months before the final volume crash, rather than reacting only after it happens.

---

## 🔄 Ensemble Consensus & Risk Classification

Rather than trusting either model alone, the two independent probability outputs are averaged into a single `Consensus_Risk_Prob` and bucketed into three action tiers that map directly onto how field sales and trade marketing actually operate.

| Tier | Threshold | Action |
|---|---|---|
| 🔴 **CRITICAL RISK** | ≥ 75% Consensus | Both models agree with high confidence — immediate localized intervention required |
| 🟠 **WARNING** | 50–74% Consensus | Early indicators of decline — monitor closely or apply light trade marketing |
| 🟢 **SAFE** | < 50% Consensus | SKU exhibits healthy momentum and distribution stability |

### Why Not Trust a Single Model's Output?

Averaging two structurally different algorithms (bagging vs. boosting) means an error unique to one model's architecture is unlikely to be reproduced by the other. This has two practical effects:

- **Fewer false positives** — reduces wasted promotional budget chasing SKUs that were never really at risk
- **Fewer false negatives** — a SKU has to fool *two* different learning strategies simultaneously to slip through undetected

---

## 🏗️ Pipeline Architecture

```
Raw Transactional Data (10-month rolling window)
        │
        ▼
┌─────────────────────────────┐
│  Phase 1: Data Extraction   │  ← Geographic hierarchy join (branch → province
│  & Preprocessing            │    → municipality → Barangay), routing barcode
│                             │    validation, high-velocity SKU exclusion
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  Phase 2: Time-Series       │  ← "Time Machine" split: Months 1-9 = features,
│  Windowing                  │    Month 10 = known outcome (training);
│                             │    window shifted +1 month for live prediction
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  Phase 3: Feature           │  ← 9 features across 4 signal categories,
│  Engineering                │    computed per SKU x Barangay
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  Phase 4: Dual-Model         │  ← Random Forest + XGBoost, both corrected
│  Training                   │    for class imbalance, 80/20 train-test split
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│  Phase 5: Ensemble Scoring   │  ← Consensus_Risk_Prob = avg(RF_prob, XGB_prob)
│  & Classification            │    → CRITICAL / WARNING / SAFE
└─────────────────────────────┘
        │
        ▼
   Excel Output (Predictions + Feature Drivers) → Field Sales / Trade Marketing
```

---

## 📐 Methodology

### Time-Series Windowing ("The Time Machine")

Supervised learning requires a known outcome to learn from. The 10-month dataset is split into two phases that reuse the *same* feature engineering function, guaranteeing training and inference stay perfectly consistent:

| Phase | Features come from | Target |
|---|---|---|
| **Training** | Month 1 → Month 9 | Did Month 10 volume drop **> 50%** vs. the 9-month average? |
| **Prediction** | Month 2 → Month 10 | Unknown — the actual forecast for next month |

### Class Imbalance Correction

Dying SKUs are a minority class — most SKUs survive most months. Left uncorrected, both algorithms would default to predicting "safe" for everything and still post a high raw accuracy score, while silently missing every real crash:

```python
# Random Forest
class_weight='balanced'

# XGBoost — dynamic ratio computed from the actual training split
scale_pos_weight = (len(y_train) - y_train.sum()) / (y_train.sum() + 1)
```

Both models are mathematically forced to pay a real penalty for false negatives — the error that actually costs the business money.

### Data Quality Gate

Before any feature engineering occurs, records lacking a routing barcode or a valid Barangay mapping are dropped to prevent geographic misattribution — and specific high-velocity categories and pack sizes are excluded at the SQL level to keep the Python-side dataset lean.

---

## 📤 Outputs

A two-sheet Excel workbook, ready to hand directly to field sales and trade marketing without requiring any Python knowledge:

**Sheet 1 — Predictions**

| Column | Description |
|---|---|
| `branch` / `Province` / `Municipality` / `Barangay` | Full geographic hierarchy |
| `it_barcode` / `SKU_Description` | SKU identifier and human-readable name |
| `Total_Volume` | Total case volume over the feature window |
| `Custom_Trend_Score` | Momentum indicator (see Methodology) |
| `Basket_Dominance` | SKU's share of total Barangay volume |
| `Promo_Hit_Rate` / `Avg_Discount_Value` | Promotional dependency signals |
| `Consensus_Risk_Prob` | Averaged Random Forest + XGBoost probability (0–100%) |
| `Risk_Classification` | `CRITICAL RISK` / `WARNING` / `SAFE` |

**Sheet 2 — Feature Drivers**

| Column | Description |
|---|---|
| `Metric` | Feature name |
| `Importance_Score` | XGBoost feature importance (sums to 100%) — reveals which levers actually drive SKU survival |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` / `numpy` | Data manipulation, time-window slicing, vectorized feature calculations |
| `scikit-learn` | Random Forest classifier, train/test split, ROC-AUC evaluation |
| `xgboost` | Gradient-boosted classifier for the second ensemble member |
| `matplotlib` | Feature importance and risk-tier distribution visualizations |
| `openpyxl` | Excel output generation |

---

## ▶️ How to Run

**In Google Colab (recommended):**

Click the **Open in Colab** badge at the top of this README. Run all cells top to bottom via **Runtime → Run all**. All sections are fully annotated with methodology notes.

**Locally:**

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
pip install pandas numpy scikit-learn xgboost matplotlib openpyxl
jupyter notebook Predictive_SKU_Viability_Churn_Forecasting.ipynb
```

> The notebook generates a synthetic dataset in-memory and requires no external database, credentials, or setup to run in demo mode.

---

*Built with: Python 3 · pandas · scikit-learn · XGBoost · Matplotlib · openpyxl*
