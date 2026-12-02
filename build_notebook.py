"""
Builds System_Design_Project.ipynb from the cells below.
Run:  python build_notebook.py          (writes the notebook)
      python build_notebook.py --run    (writes it AND executes it, saving outputs)
"""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
NB_PATH = HERE / "System_Design_Project.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------------------
md("""
# E-Commerce Data Warehouse, OLAP and Customer Churn Prediction

**Dataset:** UCI Online Retail (the same data as Kaggle `carrie1/ecommerce-data`).
A UK online gift shop, 1 Dec 2010 to 9 Dec 2011, about 5.4 lakh invoice lines.

**Pipeline (end to end):**

| Section | What happens |
|---|---|
| **A. Data understanding and preprocessing** | Load, explore, clean, handle missing values, duplicates, cancellations, outliers |
| **B. Data warehouse and OLAP** | Integrate and transform data, build a **star schema** (1 fact + 3 dimension tables), load it into a **SQLite** warehouse, run OLAP: roll-up, drill-down, slice, dice, pivot |
| **C. Data mining: churn prediction** | Build customer features from the past, label who churned in the next 90 days, train and compare 3 models |

Raw CSV -> Clean -> Integrate -> Transform -> Star schema -> SQLite warehouse -> OLAP / ML
""")

code("""
# Import required libraries
import os
import sqlite3
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, classification_report, confusion_matrix,
                             RocCurveDisplay)

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
sns.set_theme(style="whitegrid")

DATA_PATH = "data/data.csv"
WAREHOUSE_DIR = "outputs/warehouse"
FIG_DIR = "outputs/figures"
DB_PATH = "outputs/warehouse/retail_dw.sqlite"
os.makedirs(WAREHOUSE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42

def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150)
    plt.show()

print("Libraries imported successfully!")
""")

# ---------------------------------------------------------------------------
md("""
---
# SECTION A: Data understanding and preprocessing

## A1. Load the dataset
`encoding='ISO-8859-1'` is needed because some product names have non-UTF-8 characters.
`InvoiceNo` and `StockCode` are read as text, because some values have letters (e.g. `C536379`, `85123A`).
""")

code("""
df = pd.read_csv(DATA_PATH, encoding="ISO-8859-1",
                 dtype={"InvoiceNo": str, "StockCode": str})

print("Dataset loaded successfully!")
print("Shape of dataset:", df.shape)
df.head()
""")

md("## A2. Explore the data: columns, types, summary")

code("""
print("Columns:", df.columns.tolist())
print()
df.info()
""")

code("""
df.describe(include="all")
""")

code("""
print("Unique customers :", df["CustomerID"].nunique())
print("Unique products  :", df["StockCode"].nunique())
print("Unique countries :", df["Country"].nunique())
print("Unique invoices  :", df["InvoiceNo"].nunique())
""")

md("""
**What we notice:**
* `Quantity` and `UnitPrice` have **negative** minimums. These are returns, cancellations and accounting adjustments, not sales.
* `CustomerID` is missing in many rows (guest checkouts).
* Most rows come from the United Kingdom.
""")

md("## A3. Missing values")

code("""
missing = pd.DataFrame({
    "MissingCount": df.isnull().sum(),
    "MissingPercent": (df.isnull().mean() * 100).round(2)
})
missing
""")

code("""
plt.figure(figsize=(8, 4))
missing["MissingPercent"].plot(kind="bar", color="#4C72B0")
plt.title("Percent of missing values per column")
plt.ylabel("% missing")
save_fig("A3_missing_values")
""")

md("## A4. Duplicates")

code("""
print("Total exact duplicate rows:", df.duplicated().sum())
""")

md("""
## A5. Cleaning steps
1. Strip spaces in column names and text values.
2. Remove exact duplicate rows.
3. Fill missing `Description` with `"Unknown Product"`.
4. Convert data types (`CustomerID` -> nullable integer, `InvoiceDate` -> datetime).
5. Flag cancelled invoices (they start with `C`).
""")

code("""
df_clean = df.copy()

# 1. Tidy text
df_clean.columns = df_clean.columns.str.strip()
for col in ["InvoiceNo", "StockCode", "Description", "Country"]:
    df_clean[col] = df_clean[col].astype("string").str.strip()

# 2. Duplicates
before = len(df_clean)
df_clean = df_clean.drop_duplicates()
print("Rows before removing duplicates:", before)
print("Rows after removing duplicates :", len(df_clean))
print("Duplicates removed             :", before - len(df_clean))

# 3. Missing descriptions
df_clean["Description"] = df_clean["Description"].fillna("Unknown Product")

# 4. Data types
df_clean["CustomerID"] = pd.to_numeric(df_clean["CustomerID"], errors="coerce").astype("Int64")
df_clean["Quantity"] = pd.to_numeric(df_clean["Quantity"], errors="coerce")
df_clean["UnitPrice"] = pd.to_numeric(df_clean["UnitPrice"], errors="coerce")
df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"], errors="coerce")
df_clean = df_clean.dropna(subset=["InvoiceDate", "Quantity", "UnitPrice"])

# 5. Cancellations
df_clean["IsCancelled"] = df_clean["InvoiceNo"].str.startswith("C")
print()
print("Cancelled lines:", int(df_clean["IsCancelled"].sum()))
print("Normal lines   :", int((~df_clean["IsCancelled"]).sum()))
print()
print(df_clean.dtypes)
""")

md("""
## A6. Build the valid sales dataset
A real sale must be: **not cancelled**, **quantity > 0**, **unit price > 0**.

We also remove non-product stock codes (postage, bank charges, manual adjustments, etc.).
They are not products a customer buys, so they would distort product analysis.
""")

code("""
NON_PRODUCT_CODES = ["POST", "DOT", "M", "C2", "BANK CHARGES", "PADS", "D", "CRUK", "AMAZONFEE", "S", "B"]

df_sales = df_clean[
    (~df_clean["IsCancelled"]) &
    (df_clean["Quantity"] > 0) &
    (df_clean["UnitPrice"] > 0) &
    (~df_clean["StockCode"].str.upper().isin(NON_PRODUCT_CODES))
].copy()

print("Cleaned records    :", len(df_clean))
print("Valid sales records:", len(df_sales))
print("Removed            :", len(df_clean) - len(df_sales))
""")

md("""
### A6b. Remove sales that were later cancelled
**Fix over the original:** dropping the cancellation lines is not enough. The *original* sale line
is still there, so a cancelled order still counts as revenue. Example: one order of **80,995**
units of "PAPER CRAFT, LITTLE BIRDIE" was cancelled minutes later, but the original notebook
counts it as the 2nd best product.

We pair every cancellation with one sale that has the **same customer, product and quantity**,
and remove that sale.
""")

code("""
cancels = df_clean[df_clean["IsCancelled"] & df_clean["CustomerID"].notna()].copy()
cancels["Quantity"] = cancels["Quantity"].abs()

keys = ["CustomerID", "StockCode", "Quantity"]
# number each repeat of the same (customer, product, quantity) so 1 cancellation removes only 1 sale
df_sales["pair_no"] = df_sales.groupby(keys).cumcount()
cancels["pair_no"] = cancels.groupby(keys).cumcount()

matched = df_sales.reset_index().merge(cancels[keys + ["pair_no"]], on=keys + ["pair_no"])
df_sales = df_sales.drop(index=matched["index"]).drop(columns="pair_no")

print("Sales lines removed because they were cancelled:", len(matched))
print("Units removed:", int(matched["Quantity"].sum()))
print("Valid sales records now:", len(df_sales))
""")

md("""
## A7. Outlier detection (IQR method)
IQR = Q3 - Q1. A value is an outlier if it is below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.

We **flag** outliers instead of deleting them. Expensive items and bulk orders are real
business events, so deleting them would hide true revenue.
""")

code("""
def iqr_bounds(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr

for col in ["UnitPrice", "Quantity"]:
    q1, q3, iqr, lo, hi = iqr_bounds(df_sales[col])
    df_sales[f"{col}Outlier"] = (df_sales[col] < lo) | (df_sales[col] > hi)
    print(f"{col:10s} Q1={q1:.2f}  Q3={q3:.2f}  IQR={iqr:.2f}  "
          f"bounds=({lo:.2f}, {hi:.2f})  outliers={int(df_sales[f'{col}Outlier'].sum())}")
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x=df_sales["UnitPrice"], ax=axes[0], color="#4C72B0")
axes[0].set_title("Unit price (full range)")
sns.boxplot(x=df_sales["UnitPrice"].clip(upper=20), ax=axes[1], color="#55A868")
axes[1].set_title("Unit price (clipped at 20 for readability)")
save_fig("A7_price_boxplot")
""")

# ---------------------------------------------------------------------------
md("""
---
# SECTION B: Data warehouse and OLAP

## B1. Data transformation: derived columns
* `TotalAmount = Quantity x UnitPrice` (the revenue of one line)
* Date parts: year, quarter, month, day, weekday, hour
""")

code("""
df_sales["TotalAmount"] = df_sales["Quantity"] * df_sales["UnitPrice"]

d = df_sales["InvoiceDate"]
df_sales["DateKey"] = d.dt.strftime("%Y%m%d").astype(int)
df_sales["Year"] = d.dt.year
df_sales["Quarter"] = d.dt.quarter
df_sales["Month"] = d.dt.month
df_sales["MonthName"] = d.dt.month_name()
df_sales["Day"] = d.dt.day
df_sales["DayName"] = d.dt.day_name()
df_sales["Hour"] = d.dt.hour

df_sales[["InvoiceNo", "StockCode", "Quantity", "UnitPrice", "TotalAmount",
          "InvoiceDate", "DateKey", "Year", "Quarter", "MonthName", "DayName", "Hour"]].head(10)
""")

md("""
## B2. Star schema design

```
                 +----------------+
                 |  dim_customer  |
                 | CustomerKey PK |
                 +-------+--------+
                         |
+--------------+   +-----+---------+   +-------------+
| dim_product  |---|  fact_sales   |---|  dim_date   |
| ProductKey PK|   | CustomerKey FK|   | DateKey PK  |
+--------------+   | ProductKey FK |   +-------------+
                   | DateKey FK    |
                   | Quantity      |
                   | UnitPrice     |
                   | TotalAmount   |
                   +---------------+
```

* **Fact table** = measurable events (one row per invoice line): quantity, price, amount.
* **Dimension tables** = descriptive context: *who* bought, *what*, *when*.
* **Surrogate keys** (`CustomerKey`, `ProductKey`) are simple integers made by us. They make joins
  fast and protect the warehouse if source IDs change.
* **Grain** of the fact table: one product line on one invoice.
""")

md("""
## B3. Customer dimension
**Fix over the original:** some customers appear with **more than one country**. A plain
`drop_duplicates(['CustomerID','Country'])` gives the same customer two rows, and joining that
to the sales table duplicates sales rows. We keep each customer's **most frequent** country,
so there is exactly one row per customer.

Rows without a `CustomerID` (guest checkouts) cannot be linked to a customer. We keep them in the
fact table under a special **"Unknown customer" (CustomerKey = 0)** row, so total revenue stays correct.
""")

code("""
known = df_sales[df_sales["CustomerID"].notna()]

multi_country = known.groupby("CustomerID")["Country"].nunique()
print("Customers seen in more than one country:", int((multi_country > 1).sum()))

main_country = (known.groupby(["CustomerID", "Country"]).size()
                .reset_index(name="n")
                .sort_values(["CustomerID", "n"], ascending=[True, False])
                .drop_duplicates("CustomerID")[["CustomerID", "Country"]])

cust_metrics = known.groupby("CustomerID").agg(
    FirstPurchaseDate=("InvoiceDate", "min"),
    LastPurchaseDate=("InvoiceDate", "max"),
    TotalOrders=("InvoiceNo", "nunique"),
    TotalQuantity=("Quantity", "sum"),
    TotalRevenue=("TotalAmount", "sum"),
).reset_index()

reference_date = df_sales["InvoiceDate"].max()
cust_metrics["Recency"] = (reference_date - cust_metrics["LastPurchaseDate"]).dt.days
cust_metrics["AverageOrderValue"] = cust_metrics["TotalRevenue"] / cust_metrics["TotalOrders"]

dim_customer = main_country.merge(cust_metrics, on="CustomerID", how="left")
dim_customer = dim_customer.sort_values("CustomerID").reset_index(drop=True)
dim_customer.insert(0, "CustomerKey", range(1, len(dim_customer) + 1))

print("Customer dimension rows:", len(dim_customer),
      "| unique CustomerIDs:", dim_customer["CustomerID"].nunique())
dim_customer.head()
""")

md("""
### Customer segmentation (discretization, RFM)
We split each RFM measure into 3 equal-sized groups (tertiles) with `pd.qcut`.
* **R**ecency: days since last purchase (lower is better)
* **F**requency: number of orders
* **M**onetary: total money spent
""")

code("""
def tertile(series, labels):
    return pd.qcut(series.rank(method="first"), q=3, labels=labels)

dim_customer["RecencySegment"] = tertile(dim_customer["Recency"], ["Recent", "Moderate", "At Risk"])
dim_customer["FrequencySegment"] = tertile(dim_customer["TotalOrders"], ["Low", "Medium", "High"])
dim_customer["MonetarySegment"] = tertile(dim_customer["TotalRevenue"], ["Low", "Medium", "High"])

# Add the "Unknown customer" member for guest checkouts
unknown = pd.DataFrame([{"CustomerKey": 0, "CustomerID": pd.NA, "Country": "Unknown"}])
dim_customer = pd.concat([unknown, dim_customer], ignore_index=True)

dim_customer[["CustomerKey", "CustomerID", "Country", "Recency", "RecencySegment",
              "TotalOrders", "FrequencySegment", "TotalRevenue", "MonetarySegment"]].head(8)
""")

md("""
## B4. Product dimension
**Fix over the original:** one `StockCode` can have several slightly different descriptions.
We keep the most common description for each product.
""")

code("""
main_desc = (df_sales.groupby(["StockCode", "Description"]).size()
             .reset_index(name="n")
             .sort_values(["StockCode", "n"], ascending=[True, False])
             .drop_duplicates("StockCode")[["StockCode", "Description"]])

prod_metrics = df_sales.groupby("StockCode").agg(
    AverageSellingPrice=("UnitPrice", "mean"),
    TotalUnitsSold=("Quantity", "sum"),
    TotalRevenue=("TotalAmount", "sum"),
    TotalInvoices=("InvoiceNo", "nunique"),
).reset_index()

dim_product = main_desc.merge(prod_metrics, on="StockCode", how="left")
dim_product = dim_product.sort_values("StockCode").reset_index(drop=True)
dim_product.insert(0, "ProductKey", range(1, len(dim_product) + 1))

print("Product dimension rows:", len(dim_product))
dim_product.sort_values("TotalRevenue", ascending=False).head(10)
""")

md("""
## B5. Date dimension
**Fix over the original:** the original date table kept `Hour` from the first sale of the day,
which means nothing at a daily grain. Our date dimension has **one row per calendar day**
(including days with no sales) and only day-level attributes. Hour stays in the fact table.
""")

code("""
all_days = pd.date_range(df_sales["InvoiceDate"].min().normalize(),
                         df_sales["InvoiceDate"].max().normalize(), freq="D")

dim_date = pd.DataFrame({"FullDate": all_days})
dim_date["DateKey"] = dim_date["FullDate"].dt.strftime("%Y%m%d").astype(int)
dim_date["Year"] = dim_date["FullDate"].dt.year
dim_date["Quarter"] = dim_date["FullDate"].dt.quarter
dim_date["Month"] = dim_date["FullDate"].dt.month
dim_date["MonthName"] = dim_date["FullDate"].dt.month_name()
dim_date["Day"] = dim_date["FullDate"].dt.day
dim_date["DayName"] = dim_date["FullDate"].dt.day_name()
dim_date["IsWeekend"] = dim_date["FullDate"].dt.dayofweek >= 5
dim_date = dim_date[["DateKey", "FullDate", "Year", "Quarter", "Month", "MonthName",
                     "Day", "DayName", "IsWeekend"]]

print("Date dimension rows:", len(dim_date),
      "| days that had sales:", df_sales["DateKey"].nunique())
dim_date.head()
""")

md("## B6. Fact table: replace natural IDs with surrogate keys")

code("""
cust_key_map = dim_customer.dropna(subset=["CustomerID"]).set_index("CustomerID")["CustomerKey"]
prod_key_map = dim_product.set_index("StockCode")["ProductKey"]

fact_sales = pd.DataFrame({
    "InvoiceNo": df_sales["InvoiceNo"].astype(str),
    "CustomerKey": df_sales["CustomerID"].map(cust_key_map).fillna(0).astype(int),
    "ProductKey": df_sales["StockCode"].map(prod_key_map).astype(int),
    "DateKey": df_sales["DateKey"],
    "Hour": df_sales["Hour"],
    "Quantity": df_sales["Quantity"].astype(int),
    "UnitPrice": df_sales["UnitPrice"],
    "TotalAmount": df_sales["TotalAmount"].round(2),
}).reset_index(drop=True)

print("Fact table shape:", fact_sales.shape)
print("Lines from guest checkouts (CustomerKey = 0):", int((fact_sales["CustomerKey"] == 0).sum()))
fact_sales.head(10)
""")

md("## B7. Validate the star schema (primary keys and foreign keys)")

code("""
print("========== DATA WAREHOUSE SUMMARY ==========")
print("fact_sales  :", fact_sales.shape)
print("dim_customer:", dim_customer.shape)
print("dim_product :", dim_product.shape)
print("dim_date    :", dim_date.shape)

print("\\nPRIMARY KEYS UNIQUE?")
print("CustomerKey:", dim_customer["CustomerKey"].is_unique)
print("ProductKey :", dim_product["ProductKey"].is_unique)
print("DateKey    :", dim_date["DateKey"].is_unique)

print("\\nEVERY FACT FOREIGN KEY FOUND IN ITS DIMENSION?")
print("CustomerKey:", fact_sales["CustomerKey"].isin(dim_customer["CustomerKey"]).all())
print("ProductKey :", fact_sales["ProductKey"].isin(dim_product["ProductKey"]).all())
print("DateKey    :", fact_sales["DateKey"].isin(dim_date["DateKey"]).all())

print("\\nNO REVENUE LOST?")
print("Revenue in clean sales data:", round(df_sales["TotalAmount"].sum(), 2))
print("Revenue in fact table      :", round(fact_sales["TotalAmount"].sum(), 2))

print("\\nMissing values in fact table:", int(fact_sales.isnull().sum().sum()))
""")

md("""
## B8. Load the warehouse: CSV files + SQLite database
SQLite is a real SQL database stored in one file. We create the tables with
**PRIMARY KEY** and **FOREIGN KEY** constraints, then load the data.
""")

code("""
fact_sales.to_csv(f"{WAREHOUSE_DIR}/fact_sales.csv", index=False)
dim_customer.to_csv(f"{WAREHOUSE_DIR}/dim_customer.csv", index=False)
dim_product.to_csv(f"{WAREHOUSE_DIR}/dim_product.csv", index=False)
dim_date.to_csv(f"{WAREHOUSE_DIR}/dim_date.csv", index=False)

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)
con = sqlite3.connect(DB_PATH)
con.execute("PRAGMA foreign_keys = ON")

con.executescript('''
CREATE TABLE dim_customer (
    CustomerKey INTEGER PRIMARY KEY, CustomerID INTEGER, Country TEXT,
    FirstPurchaseDate TEXT, LastPurchaseDate TEXT, TotalOrders INTEGER,
    TotalQuantity INTEGER, TotalRevenue REAL, Recency INTEGER, AverageOrderValue REAL,
    RecencySegment TEXT, FrequencySegment TEXT, MonetarySegment TEXT);
CREATE TABLE dim_product (
    ProductKey INTEGER PRIMARY KEY, StockCode TEXT UNIQUE, Description TEXT,
    AverageSellingPrice REAL, TotalUnitsSold INTEGER, TotalRevenue REAL, TotalInvoices INTEGER);
CREATE TABLE dim_date (
    DateKey INTEGER PRIMARY KEY, FullDate TEXT, Year INTEGER, Quarter INTEGER, Month INTEGER,
    MonthName TEXT, Day INTEGER, DayName TEXT, IsWeekend INTEGER);
CREATE TABLE fact_sales (
    SalesID INTEGER PRIMARY KEY AUTOINCREMENT, InvoiceNo TEXT,
    CustomerKey INTEGER REFERENCES dim_customer(CustomerKey),
    ProductKey INTEGER REFERENCES dim_product(ProductKey),
    DateKey INTEGER REFERENCES dim_date(DateKey),
    Hour INTEGER, Quantity INTEGER, UnitPrice REAL, TotalAmount REAL);
CREATE INDEX ix_fact_date ON fact_sales(DateKey);
CREATE INDEX ix_fact_customer ON fact_sales(CustomerKey);
CREATE INDEX ix_fact_product ON fact_sales(ProductKey);
''')

def to_sql_ready(frame):
    out = frame.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        elif isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype(str).replace("nan", None)
    return out

to_sql_ready(dim_customer).to_sql("dim_customer", con, if_exists="append", index=False)
to_sql_ready(dim_product).to_sql("dim_product", con, if_exists="append", index=False)
to_sql_ready(dim_date).to_sql("dim_date", con, if_exists="append", index=False)
fact_sales.to_sql("fact_sales", con, if_exists="append", index=False, chunksize=50000)
con.commit()

print("Foreign key violations:", con.execute("PRAGMA foreign_key_check").fetchall())
for t in ["fact_sales", "dim_customer", "dim_product", "dim_date"]:
    print(f"{t:13s} rows in SQLite:", con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])

def sql(query):
    return pd.read_sql_query(query, con)
""")

md("""
## B9. OLAP operations
OLAP = looking at the same data cube (Time x Product x Customer x Measures) from different angles.
We run each operation as a **SQL query on the warehouse**.

### Roll-up: go up the hierarchy (Month -> Year)
""")

code("""
rollup = sql('''
SELECT d.Year,
       ROUND(SUM(f.TotalAmount), 2) AS TotalRevenue,
       SUM(f.Quantity)              AS TotalQuantity,
       COUNT(DISTINCT f.InvoiceNo)  AS TotalInvoices
FROM fact_sales f JOIN dim_date d ON f.DateKey = d.DateKey
GROUP BY d.Year ORDER BY d.Year
''')
rollup
""")

md("### Drill-down: go down the hierarchy (Year -> Month)")

code("""
drilldown = sql('''
SELECT d.Year, d.Month, d.MonthName,
       ROUND(SUM(f.TotalAmount), 2) AS TotalRevenue,
       SUM(f.Quantity)              AS TotalQuantity,
       COUNT(DISTINCT f.InvoiceNo)  AS TotalInvoices
FROM fact_sales f JOIN dim_date d ON f.DateKey = d.DateKey
GROUP BY d.Year, d.Month, d.MonthName ORDER BY d.Year, d.Month
''')
drilldown
""")

code("""
plt.figure(figsize=(11, 4))
labels = drilldown["MonthName"].str[:3] + " " + drilldown["Year"].astype(str)
plt.bar(labels, drilldown["TotalRevenue"] / 1000, color="#4C72B0")
plt.title("Monthly revenue (drill-down)")
plt.ylabel("Revenue (thousand GBP)")
plt.xticks(rotation=45)
plt.figtext(0.01, 0.01, "Note: Dec 2011 has data only up to 9 Dec.", fontsize=8)
save_fig("B9_monthly_revenue")
""")

md("""
### Slice: fix ONE dimension to one value (Country = 'Germany')
""")

code("""
slice_germany = sql('''
SELECT d.Quarter,
       ROUND(SUM(f.TotalAmount), 2) AS TotalRevenue,
       COUNT(DISTINCT f.InvoiceNo)  AS TotalInvoices
FROM fact_sales f
JOIN dim_date d     ON f.DateKey = d.DateKey
JOIN dim_customer c ON f.CustomerKey = c.CustomerKey
WHERE c.Country = 'Germany' AND d.Year = 2011
GROUP BY d.Quarter ORDER BY d.Quarter
''')
print("Slice: Country = Germany, Year = 2011")
slice_germany
""")

md("""
### Dice: filter on TWO OR MORE dimensions (Countries x Quarter)
""")

code("""
dice = sql('''
SELECT c.Country, d.Quarter,
       ROUND(SUM(f.TotalAmount), 2) AS TotalRevenue,
       COUNT(DISTINCT f.InvoiceNo)  AS TotalInvoices
FROM fact_sales f
JOIN dim_date d     ON f.DateKey = d.DateKey
JOIN dim_customer c ON f.CustomerKey = c.CustomerKey
WHERE c.Country IN ('France', 'Germany', 'EIRE')
  AND d.Year = 2011 AND d.Quarter IN (3, 4)
GROUP BY c.Country, d.Quarter ORDER BY c.Country, d.Quarter
''')
print("Dice: Country in (France, Germany, EIRE) AND Year 2011 AND Quarter in (3, 4)")
dice
""")

md("### Pivot: rotate the cube (Countries as rows, Quarters as columns)")

code("""
country_q = sql('''
SELECT c.Country, d.Year || '-Q' || d.Quarter AS YearQuarter, SUM(f.TotalAmount) AS Revenue
FROM fact_sales f
JOIN dim_date d     ON f.DateKey = d.DateKey
JOIN dim_customer c ON f.CustomerKey = c.CustomerKey
GROUP BY c.Country, YearQuarter
''')
pivot = country_q.pivot_table(index="Country", columns="YearQuarter",
                              values="Revenue", aggfunc="sum", fill_value=0)
pivot["Total"] = pivot.sum(axis=1)
pivot = pivot.sort_values("Total", ascending=False).head(10).round(0)
pivot
""")

code("""
plt.figure(figsize=(10, 5))
heat = pivot.drop(columns="Total").drop(index="United Kingdom", errors="ignore")
sns.heatmap(heat / 1000, annot=True, fmt=".0f", cmap="Blues", cbar_kws={"label": "thousand GBP"})
plt.title("Revenue by country and quarter (pivot; UK removed so others are visible)")
save_fig("B9_pivot_heatmap")
""")

md("### Extra business questions answered by the warehouse")

code("""
top_products = sql('''
SELECT p.Description, ROUND(SUM(f.TotalAmount), 2) AS Revenue, SUM(f.Quantity) AS Units
FROM fact_sales f JOIN dim_product p ON f.ProductKey = p.ProductKey
GROUP BY p.Description ORDER BY Revenue DESC LIMIT 10
''')
by_weekday = sql('''
SELECT d.DayName, ROUND(SUM(f.TotalAmount), 2) AS Revenue
FROM fact_sales f JOIN dim_date d ON f.DateKey = d.DateKey
GROUP BY d.DayName ORDER BY Revenue DESC
''')
by_hour = sql('''
SELECT Hour, ROUND(SUM(TotalAmount), 2) AS Revenue FROM fact_sales GROUP BY Hour ORDER BY Hour
''')

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
axes[0].barh(top_products["Description"].str[:28][::-1], top_products["Revenue"][::-1] / 1000, color="#4C72B0")
axes[0].set_title("Top 10 products by revenue"); axes[0].set_xlabel("thousand GBP")
axes[1].bar(by_weekday["DayName"].str[:3], by_weekday["Revenue"] / 1000, color="#55A868")
axes[1].set_title("Revenue by weekday (no Saturday sales in data)"); axes[1].set_ylabel("thousand GBP")
axes[2].bar(by_hour["Hour"], by_hour["Revenue"] / 1000, color="#C44E52")
axes[2].set_title("Revenue by hour of day"); axes[2].set_xlabel("hour")
save_fig("B9_business_questions")
top_products
""")

# ---------------------------------------------------------------------------
md("""
---
# SECTION C: Data mining: customer churn prediction

## C1. The idea (and why we split time)
"Churn" = a customer stops buying. We pretend today is **90 days before the last date** in the data (the *cutoff*).

* **Features** come only from purchases **before** the cutoff (the past).
* **Label**: `Churn = 1` if the customer makes **no** purchase in the 90 days **after** the cutoff.

This avoids **data leakage**: the model never sees the future while learning.
""")

code("""
reference_date = df_sales["InvoiceDate"].max()
cutoff_date = reference_date - pd.Timedelta(days=90)
print("Last date in data:", reference_date)
print("Cutoff date      :", cutoff_date)

hist = df_sales[(df_sales["InvoiceDate"] < cutoff_date) & df_sales["CustomerID"].notna()]
future = df_sales[(df_sales["InvoiceDate"] >= cutoff_date) & df_sales["CustomerID"].notna()]

feat = hist.groupby("CustomerID").agg(
    TotalOrders=("InvoiceNo", "nunique"),
    TotalQuantity=("Quantity", "sum"),
    TotalRevenue=("TotalAmount", "sum"),
    AverageUnitPrice=("UnitPrice", "mean"),
    UniqueProducts=("StockCode", "nunique"),
    ActiveMonths=("Month", "nunique"),
    FirstPurchase=("InvoiceDate", "min"),
    LastPurchase=("InvoiceDate", "max"),
).reset_index()

feat["Recency"] = (cutoff_date - feat["LastPurchase"]).dt.days
feat["Tenure"] = (cutoff_date - feat["FirstPurchase"]).dt.days
feat["AverageOrderValue"] = feat["TotalRevenue"] / feat["TotalOrders"]
# average gap between orders; customers with one order get their tenure as the gap
feat["AvgDaysBetweenOrders"] = np.where(
    feat["TotalOrders"] > 1,
    (feat["LastPurchase"] - feat["FirstPurchase"]).dt.days / (feat["TotalOrders"] - 1),
    feat["Tenure"])

future_buyers = set(future["CustomerID"].unique())
feat["Churn"] = (~feat["CustomerID"].isin(future_buyers)).astype(int)

print("\\nCustomers in training population:", len(feat))
print("Churned (1):", int(feat["Churn"].sum()), " Active (0):", int((feat["Churn"] == 0).sum()))
print("Churn rate :", round(feat["Churn"].mean() * 100, 1), "%")
feat.head()
""")

md("""
## C2. Features and train/test split
* Original notebook used 6 features. We add 4 more that describe *how* a customer buys:
  `UniqueProducts`, `ActiveMonths`, `Tenure`, `AvgDaysBetweenOrders`.
* 80% training, 20% testing, **stratified** so both parts have the same churn ratio.
""")

code("""
FEATURES = ["TotalOrders", "TotalQuantity", "TotalRevenue", "AverageOrderValue",
            "AverageUnitPrice", "Recency", "UniqueProducts", "ActiveMonths",
            "Tenure", "AvgDaysBetweenOrders"]

X = feat[FEATURES]
y = feat["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)

print("Train:", X_train.shape, " Test:", X_test.shape)
print("Train churn rate:", round(y_train.mean(), 3), " Test churn rate:", round(y_test.mean(), 3))
""")

md("""
## C3. Train and compare three models
* **Logistic Regression**: simple linear baseline (features scaled first).
* **Random Forest**: many decision trees voting (the model used in the original notebook).
* **Gradient Boosting**: trees built one after another, each fixing the previous errors.

We use **5-fold cross-validation** on the training set (more reliable than one split),
then a final check on the untouched test set.
""")

code("""
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows = []
for name, model in models.items():
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    rows.append({
        "Model": name,
        "CV ROC-AUC (mean)": cv_auc.mean().round(4),
        "CV ROC-AUC (std)": cv_auc.std().round(4),
        "Test Accuracy": round(accuracy_score(y_test, pred), 4),
        "Test Precision": round(precision_score(y_test, pred), 4),
        "Test Recall": round(recall_score(y_test, pred), 4),
        "Test F1": round(f1_score(y_test, pred), 4),
        "Test ROC-AUC": round(roc_auc_score(y_test, prob), 4),
    })

results = pd.DataFrame(rows).set_index("Model")
results.to_csv("outputs/model_comparison.csv")
results
""")

code("""
best_name = results["CV ROC-AUC (mean)"].idxmax()
best_model = models[best_name]
print("Best model by cross-validated ROC-AUC:", best_name)
print()
print(classification_report(y_test, best_model.predict(X_test),
                            target_names=["Active (0)", "Churn (1)"]))
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

cm = confusion_matrix(y_test, best_model.predict(X_test))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=["Active", "Churn"], yticklabels=["Active", "Churn"])
axes[0].set_title(f"Confusion matrix: {best_name}")
axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")

for name, model in models.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=axes[1], name=name)
axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random guess")
axes[1].set_title("ROC curves (test set)")
axes[1].legend(loc="lower right")
save_fig("C3_confusion_and_roc")
""")

md("## C4. Which features matter most?")

code("""
rf = models["Random Forest"]
importance = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()

plt.figure(figsize=(7, 4.5))
importance.plot(kind="barh", color="#4C72B0")
plt.title("Random Forest feature importance")
plt.xlabel("importance")
save_fig("C4_feature_importance")
importance.sort_values(ascending=False).round(4)
""")

md("""
## C5. Use the model: who should the shop contact?
We score every customer with the best model and list the highest-value customers who are likely to churn.
A shop could send them a discount or a reminder.
""")

code("""
feat["ChurnProbability"] = best_model.predict_proba(feat[FEATURES])[:, 1]
at_risk = (feat[feat["ChurnProbability"] >= 0.6]
           .sort_values("TotalRevenue", ascending=False)
           [["CustomerID", "TotalRevenue", "TotalOrders", "Recency", "ChurnProbability"]]
           .head(10))
at_risk.to_csv("outputs/high_value_at_risk_customers.csv", index=False)
print("High-value customers with churn probability >= 60%:")
at_risk.round(3)
""")

md("""
---
# Summary
* **Section A:** Raw data had duplicates, missing customer IDs, cancellations and negative values.
  We cleaned it into a valid sales dataset and flagged (not deleted) outliers.
* **Section B:** We built and validated a star schema (fact_sales + dim_customer, dim_product, dim_date),
  loaded it into SQLite with primary and foreign keys, and ran roll-up, drill-down, slice, dice and pivot as SQL.
* **Section C:** We predicted 90-day churn without leakage, compared 3 models with cross-validation, and
  produced a list of high-value at-risk customers.

All outputs are in the `outputs/` folder.
""")

code("""
con.close()
print("Done. Files created:")
for root, _, files in os.walk("outputs"):
    for f in sorted(files):
        print(" -", os.path.join(root, f))
""")

# ---------------------------------------------------------------------------
nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, NB_PATH)
print("Notebook written:", NB_PATH)

if "--run" in sys.argv:
    from nbclient import NotebookClient
    nb = nbf.read(NB_PATH, as_version=4)
    NotebookClient(nb, timeout=1200, kernel_name="python3",
                   resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, NB_PATH)
    print("Notebook executed and saved with outputs.")
