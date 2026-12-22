# Databricks notebook source
# MAGIC %md
# MAGIC # Banking Data Creation
# MAGIC
# MAGIC Generate synthetic banking data (customers, accounts, transactions, loans) for use across the Banking GenAI project.

# COMMAND ----------

# MAGIC %md
# MAGIC Step 1: Creating customer data

# COMMAND ----------


from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import StructType, StructField, IntegerType, StringType

customer_data = [
    (1001, "John Smith", "Melbourne", "Individual"),
    (1002, "David Brown", "Sydney", "Individual"),
    (1003, "Peter Wilson", "Brisbane", "Individual"),
    (1004, "Sarah Johnson", "Melbourne", "Individual")
]
customer_schema = StructType([
    StructField("customer_id", IntegerType(), False),
    StructField("customer_name", StringType(), True),
    StructField("city", StringType(), True),
    StructField("customer_type", StringType(), True)
])
customer_df = spark.createDataFrame(customer_data, customer_schema)
display(customer_df)

# COMMAND ----------

# MAGIC %md
# MAGIC Create Loan Data

# COMMAND ----------


from pyspark.sql.types import DoubleType

loan_data = [
    (2001, 1001, 800000, "Residential", "Approved"),
    (2002, 1002, 650000, "Residential", "Approved"),
    (2003, 1003, 500000, "Commercial", "Approved"),
    (2004, 1004, 950000, "Residential", "Pending")
]

loan_schema = StructType([
    StructField("loan_id", IntegerType(), False),
    StructField("customer_id", IntegerType(), False),
    StructField("loan_amount", DoubleType(), True),
    StructField("loan_type", StringType(), True),
    StructField("loan_status", StringType(), True)
])

loan_df = spark.createDataFrame(
    loan_data,
    loan_schema
)

display(loan_df)

# COMMAND ----------

# MAGIC %md
# MAGIC Create Collateral data

# COMMAND ----------

collateral_data = [
    (3001, 2001, "Residential", 700000),
    (3002, 2001, "Residential", 500000),
    (3003, 2002, "Residential", 900000),
    (3004, 2003, "Commercial", 650000),
    (3005, 2004, "Residential", 1200000),
    (3006, 2004, "Residential", 300000)
]

collateral_schema = StructType([
    StructField("property_id", IntegerType(), False),
    StructField("loan_id", IntegerType(), False),
    StructField("property_type", StringType(), True),
    StructField("property_valuation", DoubleType(), True)
])

collateral_df = spark.createDataFrame(
    collateral_data,
    collateral_schema
)
display(collateral_df)


# COMMAND ----------

# MAGIC %md
# MAGIC Save data into Delta tables

# COMMAND ----------

# Identity current Unity Catalog location
context = spark.sql("""
                    SELECT current_catalog() as catalog, current_schema() as schema""").first()
print(f"Current catalog: {context.catalog}, current schema: {context.schema}")

# COMMAND ----------

customer_df.write.format("delta") \
    .mode("overwrite") \
    .saveAsTable("banking_customers")

loan_df.write.format("delta") \
    .mode("overwrite") \
    .saveAsTable("banking_loans")

collateral_df.write.format("delta") \
    .mode("overwrite") \
    .saveAsTable("banking_collateral")

# COMMAND ----------

# MAGIC %md
# MAGIC Veirfy our tables

# COMMAND ----------

# MAGIC %sql
# MAGIC select * from banking_customers;

# COMMAND ----------

# MAGIC %md
# MAGIC Our first banking business calculation

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     l.loan_id,
# MAGIC     l.loan_amount,
# MAGIC     SUM(c.property_valuation) AS total_collateral,
# MAGIC     ROUND(
# MAGIC         l.loan_amount * 100.0 /
# MAGIC         SUM(c.property_valuation), 2
# MAGIC     ) AS lvr_percentage
# MAGIC
# MAGIC FROM banking_loans l
# MAGIC
# MAGIC JOIN banking_collateral c
# MAGIC     ON l.loan_id = c.loan_id
# MAGIC
# MAGIC GROUP BY
# MAGIC     l.loan_id,
# MAGIC     l.loan_amount;