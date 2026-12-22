# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 31: Watching production and controlling cost
# MAGIC
# MAGIC The bill has doubled. You will find out **who**, then **why**, then **stop it**. The traffic below is invented, but the steps are the real ones.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

import random
random.seed(3)
rows = []
for i in range(600):
    team = random.choices(["loans", "cards", "marketing"], [4, 4, 2])[0]
    tokens = int(random.gauss(9000, 1500)) if team == "marketing" else int(random.gauss(700, 150))
    prompt = "Here is our whole 80-page manual: ... Now write a tweet." if team == "marketing" else "What is the late fee?"
    rows.append((i, team, prompt, tokens, random.randint(50, 250), 200 if random.random() > 0.03 else 429, int(random.gauss(1500, 300))))
spark.createDataFrame(rows, "request_id INT, team STRING, request STRING, input_tokens INT, output_tokens INT, status_code INT, execution_time_ms INT").createOrReplaceTempView("gateway_log")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Who? The usage table counts tokens

# COMMAND ----------

display(spark.sql("""SELECT team, count(*) AS requests, sum(input_tokens + output_tokens) AS tokens,
  round(100 * sum(input_tokens + output_tokens) / sum(sum(input_tokens + output_tokens)) OVER (), 1) AS percent_of_tokens
  FROM gateway_log GROUP BY team ORDER BY tokens DESC"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Why? The inference table shows what was sent

# COMMAND ----------

display(spark.sql("SELECT team, request, input_tokens, status_code, execution_time_ms FROM gateway_log ORDER BY input_tokens DESC LIMIT 5"))

# COMMAND ----------

# MAGIC %md
# MAGIC Marketing sends the fewest requests and uses most of the tokens, because each request contains a whole manual.
# MAGIC
# MAGIC ## 3. Stop it: a rate limit
# MAGIC In production you set this in AI Gateway. This small version shows what it does.

# COMMAND ----------

LIMIT = 50_000            # tokens for each team, for this period
used, blocked = {}, {}
for _, team, _, inp, out, *_ in rows:
    if used.get(team, 0) + inp + out > LIMIT:
        blocked[team] = blocked.get(team, 0) + 1          # a real gateway returns HTTP 429
    else:
        used[team] = used.get(team, 0) + inp + out
print("Tokens used:", used, "\nBlocked    :", blocked)

# COMMAND ----------

# MAGIC %md
# MAGIC The limit controls the cost, but it also blocks a normal team if you set one number for everybody. Fix the cause as well: retrieve the few chunks that matter and don't send the whole manual.
# MAGIC
# MAGIC ## 4. Judge a sample, not everything

# COMMAND ----------

random.seed(1)
quality = [random.random() < 0.9 for _ in range(5000)]     # about 90% of answers are good
for rate in (1.0, 0.2, 0.05):
    sample = [x for x in quality if random.random() < rate]
    print(f"sample {rate:4.0%}: {len(sample):5} judge calls, measured quality {np.mean(sample):.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC A small sample gives nearly the same picture for much less money. Keep **safety** at 100%, because one missed case can matter.
# MAGIC
# MAGIC ## The real thing
# MAGIC In your workspace, open **AI Gateway** (or Unity Gateway) in the left menu and look for usage, rate limits, guardrails and logging. Some options may be missing on Free Edition.
# MAGIC
# MAGIC ## Try it
# MAGIC Give each team its own limit so that loans and cards are never blocked.
# MAGIC
# MAGIC **For the exam:** exact request and response → inference table. Tokens by team → usage table. Too many calls → rate limit. Judge too expensive → lower the sample rate.
