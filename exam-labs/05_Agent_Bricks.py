# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 5: Agent Bricks, ready-made agents
# MAGIC
# MAGIC **Free Edition does not include Knowledge Assistant**, so this lab builds a small version of each idea. That is enough for the exam, which asks **which one to choose**.
# MAGIC
# MAGIC | Need | Agent Bricks option | In this lab |
# MAGIC |---|---|---|
# MAGIC | Fields from documents | Information Extraction | `ai_extract` |
# MAGIC | Questions over documents, with citations | Knowledge Assistant | a RAG answer with its source |
# MAGIC | Several specialists in one chat | Multi-agent Supervisor | Lab 17 |

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## Information Extraction

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT ai_extract(
# MAGIC   'Payslip. Harbour Foods Pty Ltd. Employee Asha Rao. Gross 4,538.46. Pay date 14 March 2026.',
# MAGIC   '{"employer": {"type": "string"}, "gross_pay": {"type": "number"}, "pay_date": {"type": "string", "description": "Date in YYYY-MM-DD format"}}',
# MAGIC   options => map('version', '2.0')
# MAGIC ) AS fields

# COMMAND ----------

# MAGIC %md
# MAGIC ## Knowledge Assistant idea: an answer with a citation

# COMMAND ----------

def answer_with_citation(question):
    hits = search(question, k=2)
    context = "\n".join(f"[{i}] {t}: {x}" for _, i, t, x in hits)
    return ask(f"Answer from the context and end with the source ID in square brackets.\n{context}\nQuestion: {question}")

print(answer_with_citation("How long can I pause my repayments?"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC Add `"net_pay": {"type": "number"}` to the extraction. The payslip has no net pay. What comes back?
# MAGIC
# MAGIC **For the exam:** chat over PDFs with little code → Knowledge Assistant. Documents into columns → Information Extraction. Documents **and** tables in one chat → Supervisor.
