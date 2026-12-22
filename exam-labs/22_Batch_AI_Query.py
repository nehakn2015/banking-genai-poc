# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 22: Batch work with ai_query()
# MAGIC
# MAGIC Ask one question: **is a person waiting?** If not, process the whole table with SQL.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

reviews = [(1, "The app is fast and the staff were kind."), (2, "I waited 40 minutes on the phone. Terrible."),
           (3, "Loan approved in two days. Great!"), (4, "Card was blocked on holiday and nobody helped."),
           (5, "It is fine."), (6, "Fees are too high and hard to understand.")]
spark.createDataFrame(reviews, "id INT, review STRING").write.mode("overwrite").saveAsTable(f"{DB}.reviews")

# COMMAND ----------

# MAGIC %md
# MAGIC ## One SQL statement, one model call for each row

# COMMAND ----------

out = spark.sql(f"""
  SELECT id, review,
         ai_query('{MODEL}', concat('Summarise in at most 5 words: ', review)) AS summary
  FROM {DB}.reviews""")
out.write.mode("overwrite").saveAsTable(f"{DB}.review_summaries")
display(spark.table(f"{DB}.review_summaries").orderBy("id"))

# COMMAND ----------

# MAGIC %md
# MAGIC The results are saved to a table. In real work this cell would be a **scheduled job** that handles only new rows.
# MAGIC
# MAGIC ## Fixed columns, using a schema

# COMMAND ----------

# responseFormat needs the wrapped schema. The JSON that comes back is the inner object.
ddl = "STRUCT<result:STRUCT<sentiment:STRING, topic:STRING>>"
inner = "STRUCT<sentiment:STRING, topic:STRING>"
display(spark.sql(f"""
  SELECT id, review, r.sentiment, r.topic FROM (
    SELECT id, review, from_json(ai_query('{MODEL}',
      concat('sentiment is positive, negative or neutral. topic is app, phone, loan, card, fees or other. Review: ', review),
      responseFormat => '{ddl}'), '{inner}') AS r
    FROM {DB}.reviews) ORDER BY id"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Don't let one bad row stop the job
# MAGIC With `failOnError => false`, each row returns an answer **and** an error message.

# COMMAND ----------

safe = spark.sql(f"""SELECT id, ai_query('{MODEL}', concat('One word for the mood: ', review), failOnError => false) AS out
  FROM {DB}.reviews""")
safe.printSchema()
display(safe.select("id", "out.*"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## A ready-made function for a common job

# COMMAND ----------

display(spark.sql(f"SELECT id, review, ai_analyze_sentiment(review) AS sentiment FROM {DB}.reviews ORDER BY id"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC 1. Use `ai_classify` or `ai_translate` on the reviews.
# MAGIC 2. Remove `failOnError`, change the model name to one that does not exist, and read the error.
# MAGIC
# MAGIC **For the exam:** nightly or millions of rows → `ai_query()` in a scheduled job. A user is waiting → real-time serving. One row stops the job → `failOnError => false`.
