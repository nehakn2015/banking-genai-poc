# Databricks notebook source
# MAGIC %md
# MAGIC # Clean up
# MAGIC
# MAGIC Removes only what these labs created. Your `banking_genai` schema and `banking-vs-endpoint` are not touched.
# MAGIC
# MAGIC Change `CONFIRM` to `True` to run it. **This deletes the lab tables, model, index and app for good.** The notebooks stay, so you can create everything again.

# COMMAND ----------

CONFIRM = False

# COMMAND ----------

from databricks.sdk import WorkspaceClient
w = WorkspaceClient()

steps = [
    ("app", lambda: w.apps.delete("exam-labs-bank-app")),
    ("serving endpoint", lambda: w.serving_endpoints.delete("exam-labs-router")),
    ("vector index", lambda: w.vector_search_indexes.delete_index("workspace.genai_exam_labs.policy_chunks_index")),
    ("vector endpoint, if the labs made one", lambda: w.vector_search_endpoints.delete_endpoint("exam-labs-endpoint")),
    ("secret scope", lambda: w.secrets.delete_scope("exam-labs")),
    ("schema with its tables, model, prompts and files", lambda: spark.sql("DROP SCHEMA IF EXISTS workspace.genai_exam_labs CASCADE")),
]
for name, action in steps:
    if not CONFIRM:
        print("Would delete:", name)
        continue
    try:
        action(); print("Deleted:", name)
    except Exception as e:
        print("Skipped:", name, "-", str(e)[:120])
