# Telco customer churn prediction (CM2604 coursework)

Compares KNN, Logistic Regression and Random Forest for predicting churn.

## Run
1. `pip install -r requirements.txt`
2. Download the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
   and place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in `data/`.
3. `python src/eda.py`
4. `python src/train.py` (about 3 minutes on 2 CPU cores)

Charts are saved to `figures/` and tables to `results/`.
