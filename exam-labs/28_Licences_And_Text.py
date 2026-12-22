# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 28: Licences and problem text
# MAGIC
# MAGIC Check two things before a document enters your index: **are we allowed to use it**, and **is the content safe to use?** You are building a paid product.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

sources = [
    ("S1", "Our own fee guide", "owned", "The late payment fee is $35."),
    ("S2", "Finance blog, copied", "all rights reserved", "Late fees punish people twice."),
    ("S3", "Open glossary", "CC-BY-4.0", "A deposit is the part of the price that you pay yourself."),
    ("S4", "Research data", "CC-BY-NC-4.0", "Borrowers who miss one payment often miss another."),
    ("S5", "Forum posts", "licensed for commercial use", "Pay early and you save interest."),
    ("S6", "Forum posts", "licensed for commercial use", "Only an idiot pays late, you are all useless."),
]
spark.createDataFrame(sources, "id STRING, name STRING, licence STRING, text STRING").write.mode("overwrite").saveAsTable(f"{DB}.sources")

# COMMAND ----------

# MAGIC %md
# MAGIC **Before you run the next cell**, decide which sources you may use in a paid product.

# COMMAND ----------

RULES = {"owned": "OK", "CC-BY-4.0": "OK, with credit to the author", "licensed for commercial use": "OK",
         "CC-BY-NC-4.0": "NO: non-commercial only", "all rights reserved": "NO: ask for permission"}
allowed = []
for s in sources:
    verdict = RULES.get(s[2], "NO: unknown licence, so check first")
    print(s[0], s[1], "|", s[2], "->", verdict)
    if verdict.startswith("OK"):
        allowed.append(s)

# COMMAND ----------

# MAGIC %md
# MAGIC The check uses fixed rules. Don't ask an LLM to decide what is legal. When a licence is unclear, ask a person who is responsible for it.
# MAGIC
# MAGIC ## Now check the content

# COMMAND ----------

clean = []
for s in allowed:
    r = ask_struct(f"Is this text insulting, hateful or harmful? Text: {s[3]}", "harmful:BOOLEAN, reason:STRING")
    print(s[0], "REMOVE" if r.get("harmful") else "keep", "|", r.get("reason"))
    if not r.get("harmful"):
        clean.append(s)

spark.createDataFrame(clean, "id STRING, name STRING, licence STRING, text STRING").write.mode("overwrite").saveAsTable(f"{DB}.approved_sources")
display(spark.table(f"{DB}.approved_sources"))

# COMMAND ----------

# MAGIC %md
# MAGIC The approved table keeps the licence and the source, so you can answer “where did this come from?” later.
# MAGIC
# MAGIC ## Try it
# MAGIC Add a source with the licence `"unknown"`. The safe default is to leave it out.
# MAGIC
# MAGIC **For the exam:** licence first, everything else after. Harmful text → filter or replace the **source**. Telling the LLM to ignore it is not a fix.
