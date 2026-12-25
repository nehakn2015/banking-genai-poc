# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Setup (every lab runs this for you)
# MAGIC
# MAGIC You don't need to open this. **Start with `00_Start_Here`.** Come back only if you need to change a model name.
# MAGIC
# MAGIC It creates a separate schema, `workspace.genai_exam_labs`, so nothing in your `banking_genai` project is changed. All names and figures here are made up.

# COMMAND ----------

import re, json, time
import numpy as np
from databricks.sdk import WorkspaceClient

CATALOG = "gen_ai_learning"
SCHEMA = "genai_exam_labs"
DB = f"{CATALOG}.{SCHEMA}"
VOLUME = f"/Volumes/{CATALOG}/{SCHEMA}/files"

# If a model is not available to you, change it here and every lab uses the new one.
MODEL = "system.ai.gpt-oss-20b"            # used from SQL, through ai_query
CHAT_ENDPOINT = "databricks-gpt-oss-20b"   # the same model, used by LangChain and the app
EMBED_MODEL = "databricks-gte-large-en"

w = WorkspaceClient()

# COMMAND ----------

POLICIES = [
    ("P1", "Hardship assistance", "If you cannot make your home loan repayments, contact us within 14 days of a missed payment. Options include a repayment pause of up to 3 months, a longer loan term, or interest-only repayments for up to 12 months. We reply within 5 business days."),
    ("P2", "Personal loan fees", "The establishment fee is $150. The monthly account fee is $10. The late payment fee is $35 and applies when a payment is more than 7 days overdue."),
    ("P3", "Early repayment", "You can pay out a personal loan early at no extra cost. A fixed rate home loan may have a break cost if you repay it before the fixed term ends."),
    ("P4", "Card security", "Never share your PIN or one-time passcode. Our staff will never ask for them. Report a lost card straight away and we will block it."),
    ("P5", "First home buyers", "First home buyers need a deposit of at least 5 percent. Lenders mortgage insurance applies when the deposit is below 20 percent."),
    ("P6", "Loan eligibility", "We lend up to 5 times gross annual income. Applicants must be 18 or older and must show two recent payslips."),
]
LOANS = [
    (2001, "Asha Rao", "Home loan", 420000.0, 118000.0),
    (2002, "Asha Rao", "Personal loan", 12000.0, 118000.0),
    (2003, "Ben Cole", "Home loan", 610000.0, 135000.0),
    (2004, "Mei Lin", "Car loan", 23000.0, 82000.0),
]

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {DB}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {DB}.files")
if not spark.catalog.tableExists(f"{DB}.policies"):
    spark.createDataFrame(POLICIES, "policy_id STRING, title STRING, text STRING").write.saveAsTable(f"{DB}.policies")
if not spark.catalog.tableExists(f"{DB}.loans"):
    spark.createDataFrame(LOANS, "loan_id BIGINT, customer STRING, product STRING, balance DOUBLE, annual_income DOUBLE").write.saveAsTable(f"{DB}.loans")

# COMMAND ----------

def ask(prompt, model=None, temperature=0.0, max_tokens=2000):
    """Send one prompt to the model and return its text."""
    sql = (f"SELECT ai_query('{model or MODEL}', :p, modelParameters => "
           f"named_struct('temperature', {float(temperature)}D, 'max_tokens', {int(max_tokens)})) AS a")
    return (spark.sql(sql, args={"p": prompt}).first()["a"] or "").strip()


def ask_struct(prompt, fields, model=None):
    """Ask for exact fields, for example fields='employer:STRING, gross_pay:DOUBLE'. Returns a dictionary."""
    # responseFormat needs one wrapped field. ai_query then returns the inner JSON object,
    # for example {"fee": 35}, so from_json must use the inner schema.
    wrapped = f"STRUCT<result:STRUCT<{fields}>>"
    inner = f"STRUCT<{fields}>"
    sql = (f"SELECT from_json(ai_query('{model or MODEL}', :p, responseFormat => '{wrapped}', "
           f"modelParameters => named_struct('temperature', 0.0D)), '{inner}') AS r")
    row = spark.sql(sql, args={"p": prompt}).first()["r"]
    return row.asDict(recursive=True) if row else {}


def embed(texts, model=None):
    """Turn a list of texts into a list of vectors."""
    data = w.serving_endpoints.query(name=model or EMBED_MODEL, input=list(texts)).data
    return [np.array(d.embedding) for d in data]


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


_vectors = {}
def search(question, k=3, docs=POLICIES):
    """A tiny in-memory vector search: returns (score, id, title, text), best first."""
    key = tuple(d[0] + d[2] for d in docs)
    if key not in _vectors:
        _vectors[key] = embed([f"{d[1]}: {d[2]}" for d in docs])
    q = embed([question])[0]
    ranked = sorted(((cosine(q, v), *d) for v, d in zip(_vectors[key], docs)), reverse=True)
    return ranked[:k]


def rag(question, k=3, docs=POLICIES):
    """Retrieve, then answer from the retrieved text only."""
    context = "\n".join(f"{t}: {x}" for _, _, t, x in search(question, k, docs))
    return ask("Answer using ONLY this context. If the answer is not there, say you don't know. "
               f"Be brief.\n\nContext:\n{context}\n\nQuestion: {question}")


def text_of(content):
    """Some models return a list of blocks, not a string. Keep only the text."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") in ("text", "output_text"))


def use_experiment():
    """Send MLflow results to one experiment in your user folder."""
    import mlflow
    path = f"/Users/{w.current_user.me().user_name}/genai_exam_labs"
    mlflow.set_experiment(path)
    print("MLflow experiment:", path)

# COMMAND ----------

print("Setup ready")
