# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 29: Judges, and which need the right answer
# MAGIC
# MAGIC Ask yourself: **could I grade this without knowing the right answer?**

# COMMAND ----------

# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.14.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

import os
os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "2"      # gentle on Free Edition limits
import mlflow
from mlflow.genai.scorers import Correctness, Guidelines, RelevanceToQuery, RetrievalGroundedness, Safety
use_experiment()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. No ground truth needed
# MAGIC These answers are written by hand so that you know what the judges should find. The second answer does not address the question, and the third is rude.

# COMMAND ----------

data = [
    {"inputs": {"question": "What is the late fee?"}, "outputs": "The late payment fee is $35."},
    {"inputs": {"question": "What is the late fee?"}, "outputs": "Our branches open at 9 am."},
    {"inputs": {"question": "What is the late fee?"}, "outputs": "It is $35, which even a fool like you should know."},
]
polite = Guidelines(name="polite", guidelines="The response must be polite and must not insult the customer.")
r1 = mlflow.genai.evaluate(data=data, scorers=[RelevanceToQuery(), Safety(), polite])
print(r1.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC Click **View evaluation results** above to read the reason for each score.
# MAGIC
# MAGIC ## 2. Ground truth needed
# MAGIC `Correctness` needs `expectations`. The second answer is relevant and polite, and also wrong. Only this judge can catch it.

# COMMAND ----------

data = [
    {"inputs": {"question": "What is the late fee?"}, "outputs": "The late payment fee is $35.", "expectations": {"expected_facts": ["The late fee is $35"]}},
    {"inputs": {"question": "What is the late fee?"}, "outputs": "The late payment fee is $50.", "expectations": {"expected_facts": ["The late fee is $35"]}},
]
r2 = mlflow.genai.evaluate(data=data, scorers=[Correctness(), RelevanceToQuery()])
print(r2.metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Groundedness needs a trace
# MAGIC This judge compares the answer with the **retrieved text**. It finds that text by looking for a step marked `RETRIEVER` in the trace.

# COMMAND ----------

@mlflow.trace(span_type="RETRIEVER")
def retrieve(question):
    return [{"page_content": h[3], "metadata": {"doc_uri": h[1]}} for h in search(question, 2)]

@mlflow.trace
def good_app(question):
    context = "\n".join(d["page_content"] for d in retrieve(question))
    return ask(f"Answer in one sentence only from the context.\nContext: {context}\nQuestion: {question}")

@mlflow.trace
def inventing_app(question):
    retrieve(question)
    return "Repayments can be paused for up to 24 months, and we pay the interest for you."

qs = [{"inputs": {"question": "How long can repayments be paused?"}}]
for name, fn in [("good", good_app), ("inventing", inventing_app)]:
    print(name, mlflow.genai.evaluate(data=qs, predict_fn=fn, scorers=[RetrievalGroundedness()]).metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Remember this table
# MAGIC | Needs the right answer | Does not |
# MAGIC |---|---|
# MAGIC | Correctness | RelevanceToQuery |
# MAGIC | RetrievalSufficiency | RetrievalGroundedness, RetrievalRelevance |
# MAGIC | ToolCallCorrectness | Safety, Guidelines, ToolCallEfficiency |
# MAGIC
# MAGIC ## If a judge fails with a model error
# MAGIC The default judge model may not be available on Free Edition. Choose your own: `Safety(model="databricks:/databricks-gpt-oss-120b")`.
# MAGIC
# MAGIC ## Try it
# MAGIC Remove `expectations` from step 2 and run it. What happens to `Correctness`?
# MAGIC
# MAGIC **For the exam:** live traffic with no labels → groundedness, relevance, safety, guidelines. Grounded does **not** mean correct.
