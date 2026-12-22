# Databricks notebook source
# MAGIC %md
# MAGIC # Delta Tables
# MAGIC
# MAGIC Create Delta tables in Unity Catalog to store the processed banking data for downstream use.

# COMMAND ----------

# DBTITLE 1,Delta Lake and Unity Catalog concepts
# MAGIC %md
# MAGIC ## What are Delta tables and why do we care?
# MAGIC
# MAGIC Databricks stores data as **Delta tables**: files in cloud storage plus a transaction log. That gives us:
# MAGIC
# MAGIC * **ACID transactions** — reliable, concurrent reads and writes
# MAGIC * **Schema enforcement** — bad data is rejected instead of silently corrupting the table
# MAGIC * **Time travel** — every change creates a new table *version* we can query later
# MAGIC * **Unity Catalog governance** — tables live in catalogs and schemas with permissions and lineage
# MAGIC
# MAGIC In this notebook we organize our raw banking tables into a dedicated schema and build a curated table that the GenAI notebooks can rely on.

# COMMAND ----------

# DBTITLE 1,Create banking schema
from pyspark.sql.functions import col, sum, round

spark.sql("CREATE SCHEMA IF NOT EXISTS workspace.banking_genai")
print("Created schema: workspace.banking_genai")

# COMMAND ----------

# DBTITLE 1,Build a curated loan summary
# MAGIC %md
# MAGIC ## Build a curated table
# MAGIC
# MAGIC Raw tables become one analytics-ready table. We join loans, collateral and customers, then compute each loan's **loan-to-value (LTV) ratio** = `loan_amount / total_collateral_value`. A lower LTV means the loan is better secured by the borrower's property.

# COMMAND ----------

# DBTITLE 1,Join tables and compute LTV
customers = spark.read.table("workspace.default.banking_customers")
loans = spark.read.table("workspace.default.banking_loans")
collateral = spark.read.table("workspace.default.banking_collateral")

loan_summary = (
    loans.alias("l")
    .join(collateral.alias("col"), col("l.loan_id") == col("col.loan_id"), "left")
    .join(customers.alias("c"), col("l.customer_id") == col("c.customer_id"))
    .groupBy(
        col("l.loan_id"),
        col("c.customer_name"),
        col("c.city"),
        col("l.loan_amount"),
        col("l.loan_type"),
        col("l.loan_status"),
    )
    .agg(sum(col("col.property_valuation")).alias("total_collateral_value"))
)

loan_summary = loan_summary.withColumn(
    "loan_to_value_ratio", round(col("loan_amount") / col("total_collateral_value"), 2)
)

display(loan_summary)

# COMMAND ----------

# DBTITLE 1,Write as a Delta table
# MAGIC %md
# MAGIC ## Write as a Delta table
# MAGIC
# MAGIC `saveAsTable` creates a **managed table** in Unity Catalog — Databricks handles both the storage and the metadata. From here on, any notebook (or SQL query, dashboard or AI agent) can read it.

# COMMAND ----------

# DBTITLE 1,Save loan summary table
(
    loan_summary.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable("workspace.banking_genai.loan_summary")
)

display(spark.read.table("workspace.banking_genai.loan_summary"))

# COMMAND ----------

# DBTITLE 1,Time travel
# MAGIC %md
# MAGIC ## Time travel
# MAGIC
# MAGIC Every write to a Delta table is recorded. `DESCRIBE HISTORY` shows all versions; you can query an old version with `SELECT * FROM table VERSION AS OF 0`. This is your safety net — a bad overwrite is always recoverable.

# COMMAND ----------

# DBTITLE 1,Describe table history
# MAGIC %sql
# MAGIC DESCRIBE HISTORY workspace.banking_genai.loan_summary

# COMMAND ----------

# DBTITLE 1,Table constraints
# MAGIC %md
# MAGIC ## Table constraints
# MAGIC
# MAGIC A **primary key** constraint documents each table's natural key. It matters for GenAI later: a Delta-sync Vector Search index (notebook 05) requires the source table to have a primary key. Let's declare `loan_id` as the primary key of our curated table.

# COMMAND ----------

# DBTITLE 1,Add primary key constraint
# MAGIC %sql
# MAGIC ALTER TABLE workspace.banking_genai.loan_summary
# MAGIC ALTER COLUMN loan_id SET NOT NULL;
# MAGIC
# MAGIC ALTER TABLE workspace.banking_genai.loan_summary
# MAGIC ADD CONSTRAINT loan_summary_pk PRIMARY KEY (loan_id);
# MAGIC
# MAGIC DESCRIBE EXTENDED workspace.banking_genai.loan_summary

# COMMAND ----------

# DBTITLE 1,Recap
# MAGIC %md
# MAGIC ## Recap
# MAGIC
# MAGIC * Created a governed schema `workspace.banking_genai`
# MAGIC * Built and saved a curated `loan_summary` Delta table with an LTV metric
# MAGIC * Explored Delta history, time travel and constraints
# MAGIC
# MAGIC Next: [04_Document_Processing] — banking documents and chunking for RAG.