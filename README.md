# 🇿🇦 SA Short-Term Insurance — Customer Churn Prediction
### Machine Learning · South African Market Context · Vehicle & Home Insurance

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn)
![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?logo=pandas)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## Overview

Customer churn — when a policyholder cancels or fails to renew their policy — is one of the most costly problems facing South African short-term insurers. Research consistently shows that retaining an existing customer costs **5–7× less** than acquiring a new one.

This project builds and compares three machine learning classification models to predict churn probability for SA vehicle and home insurance customers, using features grounded in the local market reality: **load-shedding exposure, premium-to-income pressure, provincial risk profiles, claims disputes, and broker vs. direct channel dynamics.**

The model produces actionable churn risk scores that an insurer can use monthly to proactively target at-risk customers before they cancel.

---

## South African Market Context

This project deliberately reflects features unique to the SA insurance landscape:

| SA-Specific Feature | Why It Matters |
|---|---|
| **Load-shedding stage** | Stages 4–6 correlate with surge/fire claims, frustration, and price-shopping |
| **Premium-to-income ratio** | SA's cost-of-living crisis makes this the #1 churn driver |
| **Provincial risk tier** | Gauteng, KZN and Western Cape carry distinct risk and churn profiles |
| **Disputed claims flag** | SA policyholders with unresolved disputes churn at nearly 2× the average rate |
| **Broker vs direct channel** | Broker-acquired customers churn significantly less due to relationship management |
| **Competitor quotes obtained** | A leading indicator of imminent cancellation — key early warning signal |

---

## Models Compared

| Model | AUC Score | Notes |
|---|---|---|
| **Logistic Regression** | Best performer | Interpretable, good for regulatory explainability requirements |
| **Random Forest** | Strong | Handles non-linearity, useful feature importance output |
| **Gradient Boosting** | Strong | High performance, captures complex interaction effects |

All models evaluated on: Accuracy, ROC-AUC, Precision, Recall, F1-Score, and 5-fold cross-validation.

---

## Outputs & Visualisations

### 1. Exploratory Data Analysis
9-panel EDA chart covering churn by province, channel, policy type, NPS score, load-shedding stage, tenure, premium-to-income distribution, disputed claims, and competitor quotes.

![EDA](images/eda_churn_analysis.png)

---

### 2. ROC Curves — All Three Models
![ROC Curves](images/roc_curves.png)

---

### 3. Confusion Matrices
![Confusion Matrices](images/confusion_matrices.png)

---

### 4. Feature Importance — Top 15 Churn Drivers
![Feature Importance](images/feature_importance.png)

---

### 5. Model Comparison
![Model Comparison](images/model_comparison.png)

---

## Key Findings

```
1. PREMIUM-TO-INCOME RATIO   — Strongest churn predictor.
   Customers spending >8% of income on premiums are at high risk.

2. DISPUTED CLAIMS           — Near-2× average churn rate.
   Fast-track dispute resolution is a high-ROI retention lever.

3. BROKER CHANNEL            — Significantly lower churn.
   Broker incentive structures and relationship investment pays off.

4. COMPETITOR QUOTES         — Leading indicator.
   2+ competitor quotes = imminent cancellation within 90 days.

5. LOAD-SHEDDING STAGES 4–6  — Elevated churn.
   Targeted communication during high-stage periods reduces frustration.

6. FIRST 12 MONTHS           — Highest-risk window.
   Structured onboarding programme addresses tenure-based loyalty gap.
```

---

## Recommended Deployment Strategy

```
Monthly batch scoring → Flag top 15% risk policyholders
→ Trigger: Call centre outreach / broker alert / personalised renewal offer
→ Expected addressable churn reduction: 20–35%
```

---

## How to Run

### 1. Clone the repository
```bash
git clone https://github.com/KgosietsileMokoena/sa-insurance-churn.git
cd sa-insurance-churn
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline
```bash
python churn_prediction.py
```

This will:
- Generate the synthetic SA insurance dataset (8,000 policyholders)
- Produce all EDA charts
- Train and evaluate all three models
- Output feature importance and model comparison charts
- Print business insights and recommendations

---

## Project Structure

```
sa-insurance-churn/
│
├── churn_prediction.py       # Full ML pipeline
├── requirements.txt          # Dependencies
├── README.md                 # This file
├── sa_insurance_data.csv     # Auto-generated dataset
│
└── images/
    ├── eda_churn_analysis.png
    ├── roc_curves.png
    ├── confusion_matrices.png
    ├── feature_importance.png
    └── model_comparison.png
```

---

## Skills Demonstrated

- **Machine Learning**: Classification, ensemble methods, gradient boosting, model evaluation
- **Feature Engineering**: Domain-driven feature creation for insurance context
- **Data Analysis & EDA**: 9-panel exploratory analysis, distribution analysis, group comparisons
- **Business Translation**: Converting model outputs into actionable insurer recommendations
- **Python**: scikit-learn, Pandas, NumPy, Matplotlib
- **Insurance Domain Knowledge**: SA short-term insurance, churn dynamics, FSCA context, Treating Customers Fairly (TCF)

---

## References

- Financial Sector Conduct Authority (FSCA) — *Annual Insurance Report*
- Insurance Crime Bureau (ICB) South Africa — *Fraud Statistics*
- Association for Savings and Investment South Africa (ASISA) — *Industry Data*
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*

---

## Author

**Kgosietsile Mpho Mokoena**
📧 Kgosi.m.mokoena@outlook.com
📍 Johannesburg, South Africa

*Certifications: AI in Finance · IBM Machine Learning · Risk Management (NYIF) · Google Data Analytics · Duke Behavioral Finance · University of Pennsylvania Regulatory Compliance*
