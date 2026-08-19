# 🚀 Bank Marketing Campaign Prediction

Machine Learning project for predicting whether a bank customer will subscribe to a term deposit.

Built with a production-style ML pipeline, hyperparameter optimization, explainable AI (SHAP), and reproducible experimentation.

## 📊 Business Problem

Banks need to identify customers who are most likely to subscribe to a term deposit before launching large-scale outreach campaigns.

The goal of this project is to build an ML solution capable of predicting subscription probability while handling a highly imbalanced target variable.
#  Kagle dataset
The data is related to direct marketing campaign direct marketing campaigns of a Portuguese banking institution. 
The marketing campaigns were based on phone calls
**Dataset:** https://www.kaggle.com/datasets/sahistapatel96/bankadditionalfullcsv
### Target Variable

- `y = yes` -> Client subscribed
- `y = no` -> Client did not subscribe

## 🎯 Project Objectives

- Explore customer and campaign behavior
- Handle class imbalance correctly
- Compare multiple ML algorithms
- Optimize model performance using hyperparameter search
- Explain model decisions with SHAP
- Build a reusable production-style pipeline

## 🏗 Project Architecture

```
Bank_Marketing_ML_Project/
├── notebooks/
│   └── EDA.ipynb
├── src/
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── explainability.py
│   └── pipeline.py
├── scripts/
│   └── run_experiments.py
├── data/
│   └── bank-additional-full.csv.zip
├── artifacts/
│   ├── model_results.csv
│   ├── model_results.md
│   └── shap_summary_bar.png
└── README.md
```

## 🔍 Exploratory Data Analysis

Key findings discovered during EDA:

- Previous campaign outcomes strongly influence conversions.
- Contact method affects subscription probability.
- Customers contacted fewer times tend to convert more often.
- Economic indicators contribute significantly to prediction quality.

Full EDA notebook:

- [notebooks/EDA.ipynb](notebooks/EDA.ipynb)

## ⚙️ Modeling Approach

### Tested Models

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- XGBoost
- Hyperopt-Tuned XGBoost

## 🏆 Model Performance

### Test Set Results

| Model | F1 Score | ROC AUC |
|---|---:|---:|
| Logistic Regression | 0.4281 | 0.7939 |
| kNN | 0.3957 | 0.7333 |
| kNN (GridSearchCV) | 0.3828 | 0.7565 |
| Decision Tree | 0.3526 | 0.6372 |
| Decision Tree Optimized | 0.4804 | 0.7948 |
| XGBoost | 0.4725 | 0.8095 |
| XGBoost Random Search | 0.5118 | 0.8161 |
| XGBoost Hyperopt | 0.5132 | 0.8150 |

### Best Model

**XGBoost with Hyperopt Optimization**

- F1 Score: 0.5132
- ROC AUC: 0.8150

The optimized XGBoost model achieved the strongest balance between minority-class detection and ranking performance.

## 🧠 Model Explainability

Using SHAP, model predictions can be explained at both:

- Global level (feature importance)
- Individual prediction level

Generated artifact:

- `artifacts/shap_summary_bar.png`

Example insights:

- Campaign duration
- Previous campaign outcome
- Number of previous contacts
- Employment variation rate

were among the strongest drivers of prediction outcomes.

## 🚀 Running the Project

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Experiments

From the project root:

```bash
python scripts/run_experiments.py --output-dir artifacts --save-shap
```

### Hyperparameter Optimization

```bash
python scripts/run_experiments.py --output-dir artifacts --save-shap --run-hyperopt
```

The script defaults to:

`data/bank-additional-full.csv.zip`

## 📈 Generated Outputs

After execution, the pipeline automatically generates:

- Trained models
- Model leaderboard
- Evaluation metrics
- SHAP visualizations
- Experiment artifacts

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Hyperopt
- SHAP
- Matplotlib
- Seaborn

## 💡 What This Project Demonstrates

- End-to-end Machine Learning workflow
- Feature engineering and preprocessing
- Model optimization
- Explainable AI
- Reproducible experimentation
- Production-oriented project structure
- Business-focused evaluation of imbalanced classification problems
