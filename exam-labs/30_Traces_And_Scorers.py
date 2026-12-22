# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 30: Traces, custom scorers and expert feedback
# MAGIC
# MAGIC A **trace** shows every step of one request. A **custom scorer** is a rule that you write in Python.

# COMMAND ----------

# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.14.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

import mlflow
from mlflow.genai.scorers import scorer
from mlflow.entities import AssessmentSource, Feedback
use_experiment()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Find the slow step
# MAGIC One of these steps is slow on purpose. Find it in the trace, not in the code.

# COMMAND ----------

@mlflow.trace(span_type="RETRIEVER")
def find_policy(q): return search(q, 2)

@mlflow.trace(span_type="TOOL")
def check_credit_file(q): time.sleep(4); return "ok"

@mlflow.trace(span_type="LLM")
def write_answer(q, hits): return ask(f"Answer in one sentence.\nContext: {hits}\nQuestion: {q}")

@mlflow.trace
def bank_app(question):
    hits = find_policy(question)
    check_credit_file(question)
    return write_answer(question, hits) + " Ref: CASE-10422"

print(bank_app("What is the late fee?"))
mlflow.flush_trace_async_logging()                       # traces are saved in the background, so wait for this one
trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
for s in trace.data.spans:
    print(f"{s.name:20} {(s.end_time_ns - s.start_time_ns) / 1e9:5.1f}s")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Write your own scorer
# MAGIC An exact rule doesn't need an LLM. Code is cheaper and always gives the same result.

# COMMAND ----------

@scorer
def has_case_number(outputs):
    return bool(re.search(r"CASE-\d{5}", str(outputs)))

@scorer
def short_enough(outputs):
    words = len(str(outputs).split())
    return Feedback(value=words <= 30, rationale=f"{words} words, limit 30")

data = [{"inputs": {"question": "What is the late fee?"}, "outputs": "It is $35. Ref: CASE-10422"},
        {"inputs": {"question": "What is the late fee?"}, "outputs": "It is $35."},
        {"inputs": {"question": "What is the late fee?"}, "outputs": "word " * 50 + "CASE-10422"}]
print(mlflow.genai.evaluate(data=data, scorers=[has_case_number, short_enough]).metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. When experts disagree
# MAGIC Four experts rate the same answers from 1 to 5.

# COMMAND ----------

before = {"Answer A": [2, 3, 5, 5], "Answer B": [4, 1, 4, 2]}
after  = {"Answer A": [4, 4, 4, 5], "Answer B": [2, 2, 2, 2]}
for title, ratings in [("Before a rubric", before), ("After a rubric and practice", after)]:
    print(title)
    for k, v in ratings.items():
        print("  ", k, v, "average", np.mean(v), "| spread", max(v) - min(v))

# COMMAND ----------

# MAGIC %md
# MAGIC A large spread means that the experts use different standards. An average hides that. Write a rubric, practise together, and then use the labels.
# MAGIC
# MAGIC ## 4. Attach feedback to a trace

# COMMAND ----------

mlflow.log_feedback(trace_id=trace.info.trace_id, name="expert_rating", value=4,
                    rationale="Correct, but it should say when the fee applies.",
                    source=AssessmentSource(source_type="HUMAN", source_id="policy_expert"))
mlflow.log_expectation(trace_id=trace.info.trace_id, name="expected_response",
                       value="The late payment fee is $35 when a payment is more than 7 days overdue.",
                       source=AssessmentSource(source_type="HUMAN", source_id="policy_expert"))
print("Saved. Open the experiment, choose Traces, and look at the assessments.")

# COMMAND ----------

# MAGIC %md
# MAGIC **Feedback** judges this answer. An **expectation** records the right answer, which can become ground truth for later tests.
# MAGIC
# MAGIC **For the exam:** which step is slow or wrong → trace. Exact rule → code scorer. Style rule in words → Guidelines. Experts disagree → rubric and calibration first.
