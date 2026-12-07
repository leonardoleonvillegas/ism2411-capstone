"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Leonardo Leon
Date:   December 2026

Dataset: capstone_finance.csv — one row per small-business loan made by a
Florida community bank in 2025 (5,000 rows, 11 columns).

Business Questions:
  1. Is the loan portfolio profitable overall, and which industries make
     or lose the bank the most money?
  2. How much does the default rate rise as credit scores fall, and does the
     interest rate the bank charges rise enough to cover that extra risk?
  3. Do bigger loans blow up more often, and where do the dollar losses
     concentrate by loan size?
  4. Which Florida region has the highest default rate, and is it the same
     region that loses the most money?

AI Disclosure: [Fill in honestly per the course AI policy — e.g. "I used
Claude (Anthropic) to help write the cleaning and analysis code, the
charts, and a first draft of the report; I reviewed and ran everything."]
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Run from anywhere: every path is built relative to this script's folder,
# so the code works on a fresh download of the repo (no hardcoded paths).
BASE = Path(__file__).resolve().parent
CHARTS = BASE / "charts"
CHARTS.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


def millions(value):
    """Format dollars as -$4.56M / $1.92M for chart labels."""
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value) / 1e6:,.2f}M"

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = BASE / "data" / "capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# DATA QUALITY ISSUES OBSERVED (Milestone M13 inspection):
#  - Column names have spaces and capitals ("Loan Amount", "Loan Status")
#  - Application Date: 30 blanks, some typed another way ("03/14/2025",
#    "March 29 2025") and junk ("TBD", "pending", "unknown", "00/00/0000",
#    "2025-13-01" — there is no month 13)
#  - Loan Amount and Profit are stored as text ("$56,500.00"); Profit has
#    negatives written "-$84,596.43"
#  - Negative Profit means a net LOSS: every negative is a Default loan
#  - Industry has 46 spellings of 8 industries: wrong capitals, extra
#    spaces, and two misspellings ("Resturants", "constrction")
#  - Region (text) has 128 blanks; Credit Score (number) has 91 blanks
#  - 40 exact duplicate rows (same Loan ID entered twice)
#  - describe() shows Employees max = 9999 — a placeholder, not a real
#    small business (the next largest is 415)

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.
start_rows = len(df)

# Standardize column names: "Loan Amount" -> "loan_amount"
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicates FIRST
# Reason: a loan entered twice would double-count its amount and its
# profit/loss and make default rates look more certain than they are.
dupes = df.duplicated().sum()
df = df.drop_duplicates()
print(f"Removed {dupes} exact duplicate rows")

# Parse application_date. Try the standard format, then rescue the two
# other real formats people typed. Anything still unparseable (TBD,
# pending, unknown, 00/00/0000, month 13, blank) becomes NaT.
raw_date = df["application_date"].astype("string").str.strip()
parsed = pd.to_datetime(raw_date, format="%Y-%m-%d", errors="coerce")
parsed = parsed.fillna(pd.to_datetime(raw_date, format="%m/%d/%Y", errors="coerce"))
parsed = parsed.fillna(pd.to_datetime(raw_date, format="%B %d %Y", errors="coerce"))
df["application_date"] = parsed

# Drop rows whose date could not be recovered
# Reason: a loan with no real application date cannot be placed in the
# portfolio timeline, and it is only ~1% of rows, so dropping them does
# not change any portfolio-level result.
bad_dates = df["application_date"].isna().sum()
df = df.dropna(subset=["application_date"])
print(f"Dropped {bad_dates} rows with blank or unrecoverable dates")


# Money stored as text: strip "$" and ",", convert to float.
# The minus sign is kept, so "-$84,596.43" becomes -84596.43.
def money_to_float(col):
    return (
        col.astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )


df["loan_amount"] = money_to_float(df["loan_amount"])
df["profit"] = money_to_float(df["profit"])

# Negative profit = the bank LOST money on that loan (principal not
# repaid). We KEEP these rows. Reason: they are the whole point of the
# question "which loans blow up?" — removing them would hide every loss.
print("Negative-profit rows by status:")
print(df[df["profit"] < 0]["loan_status"].value_counts())

# Remove impossible values that describe() reveals
# Reason: 9999 employees is a placeholder someone typed, not a real small
# business (the next-largest borrower has a few hundred). Those rows'
# loan data is suspect, and there are only a handful.
impossible = (df["employees"] == 9999).sum()
df = df[df["employees"] != 9999]
print(f"Removed {impossible} rows with employees = 9999")

# Fix industry typos: case and spaces first, then the misspellings that
# value_counts() shows after standardizing.
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print("Industries after cleaning:", sorted(df["industry"].unique()))

# Clean the other text columns' spacing/case for safety
df["region"] = df["region"].str.strip().str.title()
df["loan_status"] = df["loan_status"].str.strip().str.title()

# Missing region (text column): label it "Unknown" instead of dropping.
# Reason: the loan's amount and outcome are still valid for every other
# question, so dropping 2-3% of the portfolio would understate losses.
df["region"] = df["region"].fillna("Unknown")

# Missing credit_score (number column): leave as NaN on purpose.
# Reason: filling with the median would invent risk information the bank
# never had and would push these loans into the middle credit band,
# distorting Question 2. pandas skips NaN in averages, and Question 2
# uses only loans with a known score.
print("Loans with no credit score:", df["credit_score"].isna().sum())

df = df.reset_index(drop=True)
print(f"Clean shape: {df.shape}  ({start_rows - len(df)} rows removed in total)")

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# is_default: 1 if the loan blew up, 0 otherwise -> its mean is the default rate
df["is_default"] = (df["loan_status"] == "Default").astype(int)
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

# Credit score bands (standard FICO-style cutoffs)
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 599, 649, 699, 749, 850],
    labels=["Below 600", "600-649", "650-699", "700-749", "750+"],
)

# Loan size buckets
df["size_bucket"] = pd.cut(
    df["loan_amount"],
    bins=[0, 50_000, 100_000, 250_000, 500_000],
    labels=["Up to $50K", "$50K-$100K", "$100K-$250K", "$250K-$500K"],
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoan status mix:")
print(df["loan_status"].value_counts())
print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

total_lent = df["loan_amount"].sum()
total_profit = df["profit"].sum()
overall_default = df["is_default"].mean()
print(f"\nTotal lent: ${total_lent:,.0f}")
print(f"Net profit across all loans: ${total_profit:,.0f}")
print(f"Overall default rate: {overall_default:.1%}")

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: Is the portfolio profitable overall, and which industries make or
#     lose the bank the most money?
ind = (
    df.groupby("industry")
    .agg(
        loans=("loan_id", "count"),
        default_rate=("is_default", "mean"),
        net_profit=("profit", "sum"),
    )
    .sort_values("net_profit")
)
print("\nQ1 — Net profit and default rate by industry:")
print(ind)

good_profit = df.loc[df["profit"] >= 0, "profit"].sum()
default_loss = df.loc[df["profit"] < 0, "profit"].sum()
print(f"Profit from loans that performed: ${good_profit:,.0f}")
print(f"Losses from defaulted loans:      ${default_loss:,.0f}")

plt.figure(figsize=(9, 5))
colors = ["#c0392b" if v < 0 else "#2e7d32" for v in ind["net_profit"]]
plt.barh(ind.index, ind["net_profit"] / 1_000_000, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
for i, (v, r) in enumerate(zip(ind["net_profit"], ind["default_rate"])):
    plt.text(
        v / 1_000_000,
        i,
        f"  {millions(v)}  ({r:.0%} default)  ",
        va="center",
        ha="left" if v >= 0 else "right",
        fontsize=9,
    )
plt.title("Net Profit by Industry, 2025 Loan Portfolio")
plt.xlabel("Net profit (millions of $; red = net loss)")
plt.ylabel("Industry")
plt.xlim(ind["net_profit"].min() / 1e6 * 1.6, max(ind["net_profit"].max() / 1e6 * 1.6, 0.6))
plt.tight_layout()
plt.savefig(CHARTS / "q1_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: the portfolio lost $1.24M on $498M lent — $26.9M of default
# losses outweighed $25.7M earned on good loans. Restaurants (14% of loans,
# 19.9% default rate) lost $4.56M; without them the bank would be +$3.32M.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: How much does the default rate rise as credit scores fall, and does
#     the interest rate rise enough to cover that extra risk?
scored = df.dropna(subset=["credit_score"])  # only loans with a real score
credit = scored.groupby("credit_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("is_default", "mean"),
    avg_rate=("interest_rate", "mean"),
    net_profit=("profit", "sum"),
)
print("\nQ2 — Default rate and pricing by credit band:")
print(credit)

fig, ax1 = plt.subplots(figsize=(9, 5))
x = range(len(credit))
ax1.bar(x, credit["default_rate"] * 100, color="#c0392b", alpha=0.85, label="Default rate")
for i, v in enumerate(credit["default_rate"]):
    ax1.text(i, v * 100 + 0.8, f"{v:.0%}", ha="center", fontsize=10)
ax1.set_xticks(list(x))
ax1.set_xticklabels(credit.index.astype(str))
ax1.set_xlabel("Borrower credit score band")
ax1.set_ylabel("Default rate (% of loans)")
ax1.set_ylim(0, credit["default_rate"].max() * 100 * 1.25)
ax2 = ax1.twinx()
ax2.plot(list(x), credit["avg_rate"], color="#1f3b73", marker="o", linewidth=2, label="Avg interest rate")
for i, v in enumerate(credit["avg_rate"]):
    ax2.text(i + 0.1, v - 1.1, f"{v:.1f}%", color="#1f3b73", fontsize=9)
ax2.set_ylabel("Average interest rate charged (%)")
ax2.set_ylim(0, credit["avg_rate"].max() * 1.3)
ax2.grid(False)
lines = ax1.get_legend_handles_labels()
lines2 = ax2.get_legend_handles_labels()
ax1.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper right")
plt.title("Default Rate vs. Interest Rate Charged, by Credit Score")
plt.tight_layout()
plt.savefig(CHARTS / "q2_default_by_credit_band.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: borrowers below 600 default 8x as often as 750+ (27.9% vs 3.3%)
# but pay only 2x the rate (14.4% vs 7.2%); every band below 700 loses money.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: Do bigger loans blow up more often, and where do the dollar losses
#     concentrate by loan size?
size = df.groupby("size_bucket", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("is_default", "mean"),
    dollars_lent=("loan_amount", "sum"),
    losses=("profit", lambda p: p[p < 0].sum()),
)
size["share_of_losses"] = size["losses"] / size["losses"].sum()
size["share_of_loans"] = size["loans"] / size["loans"].sum()
print("\nQ3 — Defaults and losses by loan size:")
print(size)

plot_df = pd.DataFrame(
    {
        "Share of loans": size["share_of_loans"] * 100,
        "Share of default losses": size["share_of_losses"] * 100,
    }
)
# "\$" stops matplotlib from reading "$50K-$100K" as a math formula
plot_df.index = [label.replace("$", r"\$") for label in size.index.astype(str)]
ax = plot_df.plot(kind="bar", figsize=(9, 5), color=["#7f8c8d", "#c0392b"], rot=0)
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f%%", fontsize=9)
plt.title("Big Loans Are a Small Share of Loans but Most of the Losses")
plt.xlabel("Loan size")
plt.ylabel("Percent of portfolio total (%)")
plt.tight_layout()
plt.savefig(CHARTS / "q3_losses_by_loan_size.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: default RATES are flat by size (~10-11%), but loans over $100K
# are 36% of loans and 66% of default losses — size drives the dollars.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Q4: Which region has the highest default rate, and is it the same region
#     that loses the most money?
known_region = df[df["region"] != "Unknown"]
region = (
    known_region.groupby("region")
    .agg(
        loans=("loan_id", "count"),
        default_rate=("is_default", "mean"),
        net_profit=("profit", "sum"),
    )
    .sort_values("default_rate", ascending=False)
)
print("\nQ4 — Default rate and net profit by region:")
print(region)

plt.figure(figsize=(9, 5))
ax = sns.barplot(x=region.index, y=region["default_rate"] * 100, color="#c0392b")
for i, (r, p) in enumerate(zip(region["default_rate"], region["net_profit"])):
    ax.text(i, r * 100 + 0.3, f"{r:.1%}\nnet {millions(p)}", ha="center", fontsize=9)
plt.ylim(0, region["default_rate"].max() * 100 * 1.3)
plt.title("Default Rate and Net Profit by Florida Region")
plt.xlabel("Region")
plt.ylabel("Default rate (% of loans)")
plt.tight_layout()
plt.savefig(CHARTS / "q4_default_by_region.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: see printed table — compares the riskiest region with the one
# that actually loses the most dollars.

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(BASE / "data" / "clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
