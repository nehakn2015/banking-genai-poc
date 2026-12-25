# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 1: Name the job before choosing a model
# MAGIC
# MAGIC One customer email, four different jobs. Watch how the **output** changes, because the output tells you which job it is.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

email = """Hi, I was charged a $35 late fee on 3 May on loan 2002, but I paid on time.
I have called twice and nobody helped. I am very unhappy. Please refund it. Asha Rao"""

print("SUMMARIZATION (long to short)\n", ask(f"Summarise in one short sentence:\n{email}"), "\n")
print("CLASSIFICATION (one label from a list)\n", ask(f"Reply with one word only: cards, loans, fraud or other.\n{email}"), "\n")
print("EXTRACTION (named facts)\n", ask_struct(f"Extract the facts:\n{email}", "loan_id:BIGINT, fee:DOUBLE, date:STRING"), "\n")
print("GENERATION (new text)\n", ask(f"Write a polite two-sentence reply that promises a review, not a refund:\n{email}"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Embedding: the odd one out
# MAGIC An embedding model does not write. It returns numbers, which let you compare meaning.

# COMMAND ----------

a, b, c = embed([email, "Customer disputes a late payment charge", "How to order a new cheque book"])
print("First five numbers:", a[:5].round(3))
print("Similar meaning  :", round(cosine(a, b), 3))
print("Different meaning:", round(cosine(a, c), 3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC 1. Ask for the sentiment of the email. Which job is that? (Classification: the output is a label.)
# MAGIC 2. Change the email to a happy one and run it again.
# MAGIC
# MAGIC **For the exam:** look at the output the business wants. A label is classification, fields are extraction, shorter text is summarization.
