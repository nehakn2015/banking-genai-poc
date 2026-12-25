# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 18: Evaluation and monitoring are different phases
# MAGIC
# MAGIC | | Evaluation | Monitoring |
# MAGIC |---|---|---|
# MAGIC | When | before release | after release |
# MAGIC | Data | a fixed test set | real traffic |
# MAGIC | Right answers known? | usually yes | usually no |

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 1: evaluation
# MAGIC Compare two prompt versions on the **same** questions.

# COMMAND ----------

test_set = [("What is the late payment fee?", "35"), ("How long can repayments be paused?", "3 months"),
            ("What deposit do first home buyers need?", "5"), ("What is the fee to replace a card?", "don't know")]
prompts = {"v1": "Answer the question.\nContext: {c}\nQuestion: {q}",
           "v2": "Answer in one sentence using only the context. If it is not there, say I don't know.\nContext: {c}\nQuestion: {q}"}

def answer(q, template):
    return ask(template.format(q=q, c="\n".join(h[3] for h in search(q, 2)))).replace("’", "'")

scores = {}
for name, template in prompts.items():
    passed = [expected in answer(q, template) for q, expected in test_set]
    scores[name] = sum(passed) / len(passed)
    print(name, passed, f"{scores[name]:.0%}")
print("Release:", max(scores, key=scores.get))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Phase 2: monitoring
# MAGIC This is an invented week of live traffic. There are no right answers here, only signals: speed, "I don't know" replies and thumbs down.

# COMMAND ----------

import random
random.seed(7)
log = []
for day in range(1, 8):
    for _ in range(40):
        trouble = day >= 5                       # something changed on day 5
        log.append((day, random.gauss(2.0, 0.4) + (1.5 if trouble else 0),
                    random.random() < (0.30 if trouble else 0.08), random.random() < (0.20 if trouble else 0.05)))
spark.createDataFrame(log, "day INT, seconds DOUBLE, said_dont_know BOOLEAN, thumbs_down BOOLEAN").createOrReplaceTempView("live_log")

display(spark.sql("""SELECT day, round(avg(seconds), 2) AS avg_seconds,
  round(avg(CAST(said_dont_know AS INT)), 2) AS dont_know_rate,
  round(avg(CAST(thumbs_down AS INT)), 2) AS thumbs_down_rate
  FROM live_log GROUP BY day ORDER BY day"""))

# COMMAND ----------

# MAGIC %md
# MAGIC Something changed on day 5. Monitoring tells you **that** it happened, not why. You then read some traces, find the cause and add the failures to the test set.
# MAGIC
# MAGIC ## Close the loop

# COMMAND ----------

test_set.append(("Can I pay out my personal loan early?", "no extra cost"))   # a question that failed in production
print("The test set now has", len(test_set), "questions. Run Phase 1 again before the next release.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC The check in Phase 1 only looks for a piece of text. Find a correct answer that it would mark as wrong. Lab 29 uses judges to solve this.
# MAGIC
# MAGIC **For the exam:** “before deployment” or “compare versions” → evaluation. “Live traffic” or “over time” → monitoring.
