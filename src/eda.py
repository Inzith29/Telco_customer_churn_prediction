"""Task 1: exploratory data analysis. Saves charts and summary tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_prep import ROOT, add_features, load_clean

FIG, RES = ROOT / "figures", ROOT / "results"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "savefig.dpi": 160})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


def rate_bars(ax, df, col, title):
    rate = df.groupby(col)["Churn"].mean().sort_values() * 100
    bars = ax.barh(rate.index.astype(str), rate.values, color=BLUE, height=0.6)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_title(title, loc="left")
    ax.set_xlim(0, 55)
    ax.set_xlabel("Churn rate (%)")


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    df = add_features(load_clean())

    # Figure 1: class distribution
    counts = df["Churn"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(["Stayed", "Churned"], counts.values, color=[BLUE, ORANGE], width=0.6)
    ax.bar_label(bars, labels=[f"{v:,} ({v / len(df):.1%})" for v in counts.values])
    ax.set_ylim(0, 5900)
    ax.set_title("Class distribution", loc="left")
    ax.set_ylabel("Customers")
    save(fig, "fig1_class_distribution.png")

    # Figure 2: churn rate by key categories
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    for ax, col in zip(axes.flat, ["Contract", "InternetService",
                                   "PaymentMethod", "TechSupport"]):
        rate_bars(ax, df, col, col)
    save(fig, "fig2_churn_by_category.png")

    # Figure 3: numeric distributions by class
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, bins in zip(axes, ["tenure", "MonthlyCharges"],
                             [np.arange(0, 75, 3), np.arange(15, 125, 5)]):
        for value, label, colour in [(0, "Stayed", BLUE), (1, "Churned", ORANGE)]:
            ax.hist(df.loc[df["Churn"] == value, col], bins=bins, density=True,
                    histtype="step", linewidth=2, label=label, color=colour)
        ax.set_title(col, loc="left")
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    save(fig, "fig3_numeric_by_churn.png")

    # Figure 4: correlation between numeric variables and churn
    cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend",
            "NumAddOns", "Churn"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.6 else "black")
    ax.set_title("Pearson correlation", loc="left")
    fig.colorbar(image, shrink=0.8)
    save(fig, "fig4_correlation.png")

    # Tables used in the report
    df.describe().round(2).to_csv(RES / "numeric_summary.csv")
    df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].median(
    ).to_csv(RES / "medians_by_churn.csv")
    print(df.describe().round(2))
    print(df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].median())
    for col in ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                "OnlineSecurity", "NewCustomer", "NumAddOns", "SeniorCitizen", "gender"]:
        print(df.groupby(col)["Churn"].agg(["mean", "size"]).round(3))
    print(corr.round(2))


if __name__ == "__main__":
    main()
