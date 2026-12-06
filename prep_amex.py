"""
prep_amex.py  -  Part A of the AmEx default prediction project (CIS 5560).

What it does, in plain words:
  1. Reads the big raw CSV files from HDFS with a fixed schema (fast, no guessing).
  2. Saves them as Parquet (a compressed, column-based format Spark reads much faster).
  3. Squashes the many monthly statements of each customer into ONE row per customer
     (last value, average, max, min of every number + last value of every category).
  4. Joins the answer column ("target": 1 = default, 0 = paid) from train_labels.csv.
  5. Writes a 20% sample as a single Parquet file you can upload to Databricks.

Usage (on the class server):
  spark-submit --master yarn prep_amex.py /user/<your_username>/amex          # train only
  spark-submit --master yarn prep_amex.py /user/<your_username>/amex all      # train + test
"""
import sys
import time

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

BASE = sys.argv[1] if len(sys.argv) > 1 else "/user/your_username/amex"
DO_TEST = len(sys.argv) > 2 and sys.argv[2] == "all"

spark = SparkSession.builder.appName("AmexPrep").getOrCreate()

ID_COLS = ["customer_ID", "S_2"]  # S_2 is the statement date
CAT_COLS = ["B_30", "B_38", "D_114", "D_116", "D_117", "D_120",
            "D_126", "D_63", "D_64", "D_66", "D_68"]  # categorical columns (per Kaggle)


def read_amex_csv(path):
    """Read an AmEx CSV with an explicit schema: IDs/categories as text, the rest as numbers."""
    header = spark.read.option("header", True).csv(path).columns  # reads only the first line
    schema = StructType([
        StructField(c, StringType() if c in ID_COLS + CAT_COLS else DoubleType(), True)
        for c in header
    ])
    df = spark.read.option("header", True).schema(schema).csv(path)
    return df.withColumn("S_2", F.to_date("S_2"))


def build_customer_features(df):
    """Turn many statements per customer into one row per customer."""
    num_cols = [c for c in df.columns if c not in ID_COLS + CAT_COLS]

    # Most recent statement of each customer (row_number 1 = latest date)
    w = Window.partitionBy("customer_ID").orderBy(F.col("S_2").desc())
    last = (df.withColumn("rn", F.row_number().over(w))
              .filter("rn = 1")
              .select("customer_ID",
                      *[F.col(c).alias(c + "_last") for c in num_cols + CAT_COLS]))

    # Summary statistics over all statements of each customer
    aggs = [F.count("S_2").alias("n_statements")]
    for c in num_cols:
        aggs += [F.avg(c).alias(c + "_mean"),
                 F.max(c).alias(c + "_max"),
                 F.min(c).alias(c + "_min")]
    stats = df.groupBy("customer_ID").agg(*aggs)

    features = stats.join(last, "customer_ID")
    # Missing categories become the word "missing" so StringIndexer can handle them
    return features.fillna("missing", subset=[c + "_last" for c in CAT_COLS])


t_start = time.time()

# ---- 1) CSV -> Parquet ----------------------------------------------------
names = ["train_data", "test_data"] if DO_TEST else ["train_data"]
for name in names:
    t0 = time.time()
    raw = read_amex_csv(f"{BASE}/raw/{name}.csv")
    raw.repartition(200).write.mode("overwrite").parquet(f"{BASE}/parquet/{name}")
    print(f"[prep] {name}: CSV -> Parquet done in {time.time() - t0:.1f} s")

# ---- 2) One row per customer + labels ------------------------------------
t0 = time.time()
train = spark.read.parquet(f"{BASE}/parquet/train_data")
print(f"[prep] train statements: {train.count():,} rows, {len(train.columns)} columns")

labels = (spark.read.option("header", True).option("inferSchema", True)
          .csv(f"{BASE}/raw/train_labels.csv"))
data = build_customer_features(train).join(labels, "customer_ID")
data.write.mode("overwrite").parquet(f"{BASE}/parquet/customer_features")

data = spark.read.parquet(f"{BASE}/parquet/customer_features")
print(f"[prep] customer table: {data.count():,} customers, {len(data.columns)} columns, "
      f"built in {time.time() - t0:.1f} s")
data.groupBy("target").count().show()

if DO_TEST:
    test = spark.read.parquet(f"{BASE}/parquet/test_data")
    build_customer_features(test).write.mode("overwrite") \
        .parquet(f"{BASE}/parquet/customer_features_test")
    print("[prep] test customer table written")

# ---- 3) 20% sample as ONE file for Databricks ----------------------------
(data.sample(withReplacement=False, fraction=0.2, seed=42)
     .coalesce(1)
     .write.mode("overwrite").parquet(f"{BASE}/parquet/customer_features_sample20"))
print("[prep] 20% sample written")

print(f"[prep] TOTAL time: {time.time() - t_start:.1f} s")
spark.stop()
