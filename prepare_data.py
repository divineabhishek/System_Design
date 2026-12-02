"""
Step 0: get the dataset ready.
Downloads the UCI Online Retail dataset (same data as Kaggle carrie1/ecommerce-data)
and saves it as data/data.csv in the same column layout as the Kaggle file.

Run:  python prepare_data.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
ZIP_PATH = DATA_DIR / "online_retail.zip"
CSV_PATH = DATA_DIR / "data.csv"
URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"

DATA_DIR.mkdir(exist_ok=True)

if not ZIP_PATH.exists():
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, ZIP_PATH)

with zipfile.ZipFile(ZIP_PATH) as z:
    xlsx_name = [n for n in z.namelist() if n.lower().endswith(".xlsx")][0]
    print("Reading", xlsx_name, "(takes 1-2 minutes)...")
    df = pd.read_excel(io.BytesIO(z.read(xlsx_name)),
                       dtype={"InvoiceNo": str, "StockCode": str})

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"]).dt.strftime("%Y-%m-%d %H:%M:%S")
df.to_csv(CSV_PATH, index=False, encoding="ISO-8859-1", errors="replace")
print("Saved", CSV_PATH, "shape:", df.shape)
