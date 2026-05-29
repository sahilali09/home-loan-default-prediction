# 🏦 Home Loan Default Prediction

Machine Learning project for predicting home loan default risk using customer financial history, external credit data, repayment behavior, and historical borrowing patterns.

## 📌 Project Overview
Loan default prediction is a critical problem in the banking and financial sector. Financial institutions must identify high-risk applicants before approving loans in order to reduce financial losses and improve credit risk management.

This project builds multiple machine learning models to predict whether a customer is likely to default on a home loan using large-scale relational banking datasets.

### 🎯 Target Variable
| Target | Meaning |
| :--- | :--- |
| **0** | Non-Defaulter |
| **1** | Defaulter |

---

## 📂 Dataset Information
The dataset contains customer applications, historical credit behavior, repayment records, and external financial information.

### Main Dataset
| Dataset | Description |
| :--- | :--- |
| `application_train.csv` | Main application data with target variable |
| `bureau.csv` | Previous loans from external financial institutions |
| `bureau_balance.csv` | Monthly bureau repayment records |
| `previous_application.csv` | Historical Home Credit applications |
| `installments_payments.csv` | Installment repayment history |
| `POS_CASH_balance.csv` | POS and cash loan balances |
| `credit_card_balance.csv` | Credit card monthly balances |

### Dataset Characteristics
* **Rows in main dataset:** 307,511
* **Columns in main dataset:** 122
* **Default rate:** 8.07%
* **Class imbalance ratio:** 11.4 : 1

---

## 🔍 Exploratory Data Analysis (EDA)
The project performs detailed exploratory analysis to understand customer behavior, financial risk patterns, and data quality issues.

**Key Findings:**
* Severe class imbalance exists between defaulters and non-defaulters.
* External credit scores (`EXT_SOURCE_1/2/3`) are among the strongest predictors of default risk.
* Younger applicants and customers with shorter employment history show higher default probability.
* Strong multicollinearity exists among loan-related variables.
* Historical repayment behavior provides strong predictive signal for loan default detection.
* Several variables contain high missing values requiring careful preprocessing.

---

## ⚙️ Data Preprocessing
The following preprocessing strategies were applied before modeling:
* **Missing value imputation** using `SimpleImputer`
* **Label encoding** for categorical variables
* **Feature scaling** using `StandardScaler`
* **Class imbalance handling** using:
  * SMOTE (Synthetic Minority Oversampling Technique)
  * Class weighting
* **Stratified train-test splitting** for balanced validation

---

## 🏗️ Feature Engineering
One of the core strengths of this project is large-scale relational feature engineering using auxiliary banking tables.

### Engineered Features
Examples of generated customer-level features:
* `EXT_SOURCE_MEAN`
* `BUREAU_DEBT_RATIO`
* `GOODS_CREDIT_RATIO`
* `INS_PAYMENT_RATIO`
* `PREV_APPROVED_COUNT`
* `BUREAU_ACTIVE_COUNT`
* `POS_SK_DPD_MAX`

### Aggregation Strategy
Historical customer behavior from multiple relational tables was aggregated into customer-level features using: `mean`, `max`, `min`, `count`, `sum`, `delinquency ratios`, and `repayment ratios`. 

*The pipeline transformed millions of transactional records into model-ready structured features.*

---

## 🤖 Machine Learning Models
The following machine learning algorithms were trained and compared:
* Logistic Regression
* Random Forest Classifier
* XGBoost
* LightGBM

### 📊 Model Evaluation
Because the dataset is highly imbalanced, evaluation focused on imbalance-aware metrics rather than accuracy alone:
* ROC-AUC Score
* Average Precision Score
* Precision-Recall Curve
* F1 Score
* Confusion Matrix
* Classification Report

### 🎯 Threshold Optimization
The default classification threshold (0.5) produced poor recall for the minority class because of severe imbalance. To improve detection of risky borrowers, the threshold was reduced to: **`threshold = 0.2`**

This significantly improved:
* minority-class recall,
* operational risk sensitivity,
* detection of high-risk applicants.

The project demonstrates the real-world tradeoff between reducing false negatives (missing risky borrowers) and reducing false positives (rejecting safe customers).

---

## 📈 Final Model Performance

| Model | Accuracy | Weighted F1 | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **LightGBM** | 0.8800 | 0.8848 | **0.7793** |
| **XGBoost** | 0.8687 | 0.8779 | 0.7676 |
| Logistic Regression | 0.3159 | 0.3937 | 0.7534 |
| Random Forest | 0.4084 | 0.5051 | 0.7251 |

---

## 🏆 Production Recommendation
**Recommended Model:** LightGBM

**Reasons:**
* Highest ROC-AUC performance
* Strong performance on structured tabular data
* Fast inference speed
* Handles missing values efficiently
* Strong feature importance interpretability
* Better operational balance after threshold optimization

---

## 📌 Key Insights
1. External credit scores are the strongest predictors of loan default.
2. Historical repayment behavior substantially improves predictive performance.
3. Boosting algorithms outperform traditional machine learning models on structured financial data.
4. Threshold tuning is critical for imbalanced banking datasets.
5. High overall accuracy can be misleading in severe imbalance scenarios.

---

## 🛠️ Tech Stack
* **Programming Language:** Python
* **Libraries & Frameworks:** Pandas, NumPy, Scikit-learn, LightGBM, XGBoost, Imbalanced-learn, Matplotlib, Seaborn