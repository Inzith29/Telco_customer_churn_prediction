"""Loading, cleaning, feature engineering and splitting of the Telco data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SEED = 42

ADD_ONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
           "TechSupport", "StreamingTV", "StreamingMovies"]


def load_clean():
    df = pd.read_csv(DATA)
    # TotalCharges is text: 11 new customers (tenure 0) have a blank value.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    # "No internet/phone service" repeats InternetService/PhoneService.
    df = df.replace({"No internet service": "No", "No phone service": "No"})
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df.drop(columns="customerID")


def add_features(df):
    """Row-wise features only, so nothing is learned from other rows."""
    df = df.copy()
    df["NumAddOns"] = (df[ADD_ONS] == "Yes").sum(axis=1)
    df["AvgMonthlySpend"] = (df["TotalCharges"] / df["tenure"].where(df["tenure"] > 0)
                             ).fillna(df["MonthlyCharges"])
    df["AutoPay"] = df["PaymentMethod"].str.contains("automatic").map(
        {True: "Yes", False: "No"})
    df["NewCustomer"] = (df["tenure"] <= 12).map({True: "Yes", False: "No"})
    return df


def get_split():
    df = add_features(load_clean())
    X, y = df.drop(columns="Churn"), df["Churn"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
