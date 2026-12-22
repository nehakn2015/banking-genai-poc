# Databricks notebook source
# MAGIC %md
# MAGIC # Data Processing
# MAGIC
# MAGIC Process the synthetic banking data using PySpark: cleaning, transformations, and feature preparation.

# COMMAND ----------

# Read customer data
customer_df = spark.read.table("banking_customers")

# Read loan data
loan_df = spark.read.table("banking_loans")

# Read collateral data
collateral_df = spark.read.table("banking_collateral")

# Display records
display(customer_df)
display(loan_df)
display(collateral_df)

# COMMAND ----------

# MAGIC %md
# MAGIC Join customer and Loan information

# COMMAND ----------

from pyspark.sql.functions import *

customer_loan_df = (
    loan_df.alias("l")
    .join(
        customer_df.alias("c"),
        col("l.customer_id") == col("c.customer_id"),
        "inner"
    )
    .select(
        col("l.loan_id"),
        col("l.customer_id"),
        col("c.customer_name"),
        col("c.city"),
        col("l.loan_amount"),
        col("l.loan_type"),
        col("l.loan_status")
    )
)

display(customer_loan_df)

# COMMAND ----------

