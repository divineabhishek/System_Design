
| File / folder | What it is |
|---|---|
| `System_Design_Project.ipynb` | **The main project.** Open it in Jupyter or VS Code. It already has all outputs saved. |
| `build_notebook.py` | Creates the notebook. `python build_notebook.py --run` rebuilds AND re-runs it. |
| `prepare_data.py` | Downloads the dataset and makes `data/data.csv`. |
| `data/data.csv` | The dataset: 541,909 rows, 8 columns. |
| `outputs/warehouse/` | The data warehouse: 4 CSV tables + `retail_dw.sqlite` (a real SQL database). |
| `outputs/figures/` | 7 charts (PNG). |
| `outputs/model_comparison.csv` | Scores of the 3 churn models. |
| `outputs/high_value_at_risk_customers.csv` | Top customers the shop may lose. |

### How to run it again
```
pip install pandas numpy scikit-learn matplotlib seaborn openpyxl nbformat nbclient
python prepare_data.py
python build_notebook.py --run
```

---

## 2. The dataset

**UCI Online Retail.** This is the same data as Kaggle `carrie1/ecommerce-data`. I took it from the
UCI archive, because UCI is the original source and needs no login.

* A UK online gift shop. Many buyers are wholesalers.
* 1 Dec 2010 to 9 Dec 2011.
* 541,909 rows. **One row = one product line on one invoice.**

| Column | Meaning |
|---|---|
| InvoiceNo | Bill number. Starts with `C` if it is a cancellation. |
| StockCode | Product code |
| Description | Product name |
| Quantity | Units bought (negative = returned) |
| InvoiceDate | Date and time |
| UnitPrice | Price of one unit, in GBP |
| CustomerID | Customer number (missing for guest checkouts) |
| Country | Customer's country |

---

## 3. The big picture

```
Raw CSV -> Clean -> Integrate -> Transform -> Star schema -> SQLite warehouse -> OLAP + Machine learning
 (A)        (A)       (B)          (B)           (B)              (B)                (B)       (C)
```

The project has 3 sections, like the original experiment.

---

## 4. Section A: Understanding and cleaning the data

### What we found
* **Missing values:** `CustomerID` is missing in 135,080 rows (24.93%). `Description` is missing in 1,454 rows (0.27%).
* **Duplicates:** 5,268 rows are exact copies.
* **Cancellations:** 9,251 lines (invoice starts with `C`).
* **Negative values:** Quantity goes down to -80,995. These are returns and fixes, not sales.

### What we did
1. Removed the 5,268 duplicates.
2. Filled missing descriptions with "Unknown Product".
3. Converted types: dates to datetime, CustomerID to integer.
4. Kept only **real sales**: not cancelled, quantity > 0, price > 0.
5. Removed non-product codes like `POST` (postage) and `BANK CHARGES`. They are fees, not products.
6. **New step, not in the original: removed sales that were later cancelled.**
   Removing the `C` lines is not enough, because the original sale stays in the data.
   We matched each cancellation to one sale with the same customer, product and quantity.
   This removed 3,083 lines (226,519 units).
   *Example:* one order of 80,995 "PAPER CRAFT, LITTLE BIRDIE" was cancelled. The original notebook counted it as the 2nd best product.
7. **Outliers (IQR method):** IQR = Q3 - Q1. A value is an outlier if it is outside `Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`.
   For UnitPrice: Q1 = 1.25, Q3 = 4.13, so the upper limit is 8.45.
   We **flag** outliers. We do not delete them, because expensive items are real sales.

**Result:** 519,485 clean sales lines.

---

## 5. Section B: Data warehouse and OLAP

### 5.1 What is a data warehouse?
A database built for **analysis**, not for daily transactions. It is organised so questions like
"revenue per country per quarter" are fast and easy.

### 5.2 Star schema
```
                 dim_customer
                      |
   dim_product --- fact_sales --- dim_date
```
* **Fact table (`fact_sales`)**: the numbers (measures). Quantity, UnitPrice, TotalAmount.
  It has 519,485 rows, one per invoice line. This level of detail is called the **grain**.
* **Dimension tables**: the context.
  * `dim_customer` (4,323 rows): who bought. Country, total orders, revenue, RFM segment.
  * `dim_product` (3,907 rows): what was bought.
  * `dim_date` (374 rows, one per day): when. Year, quarter, month, weekday, weekend flag.
* **Surrogate keys** (`CustomerKey`, `ProductKey`): simple numbers 1, 2, 3, ... that we create.
  The fact table stores only these keys, so it stays small and joins are fast.
* It is called a "star" because the fact table sits in the middle and the dimensions sit around it.

### 5.3 Fixes over the original notebook
| Problem in original | Our fix |
|---|---|
| 8 customers appear with 2 countries, so they got 2 rows. This duplicated sales when joining. | Keep each customer's most frequent country. One row per customer. |
| Guest sales (no CustomerID) were dropped, so about 1.3 lakh lines of revenue were lost. | Added an **"Unknown customer" row (CustomerKey = 0)**. Revenue in the fact table equals revenue in the clean data (9,853,365.99). |
| The date table kept the `Hour` of the first sale of each day. That means nothing per day. | One row per calendar day with day-level columns only. Hour moved to the fact table. |
| One product code had several names. | Keep the most common name. |
| Same cells repeated 2-3 times | Removed |

### 5.4 Validation
We checked that:
* every primary key is unique,
* every foreign key in the fact table exists in its dimension (**referential integrity**),
* no revenue was lost.

All checks pass. SQLite also reports **0 foreign key violations**.

### 5.5 Loading into SQLite (new)
The original only saved CSV files. We also create a real SQL database with `PRIMARY KEY`,
`FOREIGN KEY` and indexes, so the warehouse can answer SQL queries.
You can open `retail_dw.sqlite` with "DB Browser for SQLite".

### 5.6 OLAP operations
OLAP means looking at a **data cube** (Time x Product x Customer) from different angles.
Every operation here is a SQL query on the warehouse.

| Operation | Meaning | Our example | Result |
|---|---|---|---|
| **Roll-up** | Summarise to a higher level (month to year) | Revenue per year | 2010: 763,258 / 2011: 9,090,108 GBP |
| **Drill-down** | Go to more detail (year to month) | Revenue per month | November 2011 is the peak (Christmas season) |
| **Slice** | Fix **one** dimension | Country = Germany, Year = 2011, by quarter | Revenue grows every quarter |
| **Dice** | Fix **two or more** dimensions | France, Germany, EIRE x Q3, Q4 of 2011 | A smaller sub-cube |
| **Pivot** | Rotate rows and columns | Countries as rows, quarters as columns | Heatmap chart |

**Business insights:**
* Top product: REGENCY CAKESTAND 3 TIER (about 1.7 lakh GBP).
* The UK gives most of the revenue.
* Thursday is the best day. There are **no Saturday sales** in the data at all.
* Most sales happen between 10 am and 3 pm. That suits wholesale buyers who order in office hours.

---

## 6. Section C: Churn prediction (data mining)

### 6.1 What is churn?
A customer **churns** when they stop buying. Finding them early lets the shop send offers.

### 6.2 How we label it, with no data leakage
* Last date in the data: 9 Dec 2011. **Cutoff** = 90 days before = 10 Sep 2011.
* **Features** use only purchases **before** the cutoff (the past).
* **Label**: `Churn = 1` if the customer buys **nothing** in the 90 days **after** the cutoff.
* So the model never sees the future while it learns. Seeing the future would be **data leakage** and would give fake high scores.

3,363 customers in total. 1,448 churned (43.1%).

### 6.3 Features (10)
Six are from the original: TotalOrders, TotalQuantity, TotalRevenue, AverageOrderValue, AverageUnitPrice, Recency.
Four are new: **UniqueProducts**, **ActiveMonths**, **Tenure** (days since first purchase), **AvgDaysBetweenOrders**.

### 6.4 Models
| Model | Idea |
|---|---|
| Logistic Regression | Simple linear model. Used as a baseline. |
| Random Forest | Many decision trees vote. This is the original notebook's model. |
| Gradient Boosting | Trees built one by one. Each new tree fixes the errors of the last one. |

* 80/20 **stratified** split, so both parts have 43% churners.
* **5-fold cross-validation** on the training data, which is more reliable than one split.
* `class_weight="balanced"`, because there are fewer churners than active customers.

### 6.5 Results (test set, 673 customers)
| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.7418 | 0.679 | 0.595 | 0.797 | 0.681 | 0.758 |
| Random Forest | 0.7370 | 0.678 | 0.598 | 0.766 | 0.672 | 0.762 |
| Gradient Boosting | 0.7251 | 0.688 | 0.633 | 0.655 | 0.644 | 0.757 |
| *Original notebook (RF)* | - | *0.644* | *0.571* | *0.690* | *0.625* | *0.709* |

**How to read this:**
* **ROC-AUC** = how well the model ranks churners above non-churners. 0.5 is guessing, 1.0 is perfect. Ours is about 0.76.
* **Recall 0.80** = the model finds 80% of the real churners.
* **Precision 0.60** = 60% of the customers it flags really churn.
* For churn, high recall matters more: missing a churner costs more than sending one extra offer.
* All 3 models score about the same. The simple Logistic Regression is as good as the complex ones,
  so the **features matter more than the model**.
* We beat the original mainly because of the better cleaning (cancelled orders removed) and the 4 new features.

**Most important features (Random Forest):** ActiveMonths, TotalOrders, TotalRevenue, Recency.
Customers who buy often, over many months, and recently are less likely to churn.

### 6.6 Using the model
We score every customer and list the **high-value customers with churn probability of 60% or more**
(`outputs/high_value_at_risk_customers.csv`). These are the people the shop should contact first.

---

## 7. Limitations (be honest about these in a viva)
* About 25% of rows have no CustomerID. These guest buyers cannot be used for churn.
* Data covers only one year, so seasons cannot be compared across years.
* December 2011 has only 9 days of data, so its revenue looks low.
* Churn is defined by one fixed 90-day window. A different window would give different labels.
* Cancellation matching is approximate: same customer, product and quantity.

---

## 8. Likely viva questions
1. What is the difference between a fact table and a dimension table?
2. Why use surrogate keys instead of CustomerID?
3. What is the grain of your fact table?
4. Star schema vs snowflake schema: what is the difference?
5. Difference between slice and dice?
6. Why do we flag outliers instead of deleting them?
7. What is data leakage, and how did you avoid it in churn prediction?
8. Why is accuracy not enough? What does ROC-AUC tell you?
9. Why did you use stratified splitting and cross-validation?
10. Why did the original notebook show PAPER CRAFT as a top product, and why is that wrong?
