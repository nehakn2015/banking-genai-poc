# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 7: Choosing and cleaning the sources
# MAGIC
# MAGIC Bad source text gives bad answers, however good the model is. You will fix three common problems.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## Problem 1: repeated headers and footers

# COMMAND ----------

from collections import Counter

pages = ["Demo Bank Confidential\nHardship help lasts up to 3 months.\nPage 1 of 3",
         "Demo Bank Confidential\nThe late fee is $35.\nPage 2 of 3",
         "Demo Bank Confidential\nReport lost cards at once.\nPage 3 of 3"]

def clean(pages):
    normal = lambda s: re.sub(r"\d+", "#", s)          # so that "Page 1" and "Page 2" count as the same line
    seen = Counter(normal(l) for p in pages for l in p.split("\n"))
    return ["\n".join(l for l in p.split("\n") if seen[normal(l)] < len(pages)) for p in pages]

print(clean(pages))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Problem 2: an old version is still in the source

# COMMAND ----------

docs = [("F2024", "Fees 2024", "The late payment fee is $25."), ("F2026", "Fees 2026", "The late payment fee is $35.")]
print("Both versions:", rag("What is the late payment fee?", docs=docs))
print("Current only :", rag("What is the late payment fee?", docs=[d for d in docs if d[0] == "F2026"]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Problem 3: the answer is in a different kind of source
# MAGIC A balance is a live fact about one person. No policy document contains it.

# COMMAND ----------

print("From documents:", rag("What is the balance of loan 2003?"))
display(spark.sql(f"SELECT balance FROM {DB}.loans WHERE loan_id = 2003"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC Add a page to `pages` that has no footer. Does the cleaning still work? Why not? (The footer no longer appears on *every* page.)
# MAGIC
# MAGIC **For the exam:** changing facts for each customer or order → table lookup. Explanations and rules → vector search. Clean **before** you chunk.
