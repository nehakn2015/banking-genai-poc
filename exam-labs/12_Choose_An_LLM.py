# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 12: Choosing an LLM
# MAGIC
# MAGIC Don't pick by reputation. Write a small test, set the requirement, and take the **smallest model that passes**.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

candidates = ["system.ai.meta-llama-3-1-8b-instruct", "system.ai.gpt-oss-20b", "system.ai.gpt-oss-120b"]
tests = [("My card was stolen on the train", "cards"), ("What is the rate on a home loan?", "loans"),
         ("There is a payment I did not make", "fraud"), ("What time does the branch open?", "other"),
         ("I want to borrow for a car", "loans"), ("Someone copied my PIN and took money", "fraud")]

results = []
for model in candidates:
    try:
        right, start = 0, time.time()
        for text, label in tests:
            reply = ask(f"Reply with one word only: cards, loans, fraud or other.\nMessage: {text}", model=model)
            right += label in reply.lower()
        results.append((model, right / len(tests), round((time.time() - start) / len(tests), 2)))
    except Exception as e:
        print(f"Skipped {model}: not available here ({str(e)[:90]})")

display(spark.createDataFrame(results, "model STRING, accuracy DOUBLE, seconds_per_call DOUBLE"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Decide with a rule, not a feeling

# COMMAND ----------

MIN_ACCURACY, MAX_SECONDS = 0.8, 5.0
passing = [r for r in results if r[1] >= MIN_ACCURACY and r[2] <= MAX_SECONDS]
print("Pass both requirements:", [r[0] for r in passing] or "none, so relax a requirement or improve the prompt")
print("Choose the smallest   :", passing[0][0] if passing else "-", "(the list runs from small to large)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice
# MAGIC - The first call to a model can be slow, and each call here also includes SQL overhead. Compare models with each other, and don't treat the seconds as the model's true speed.
# MAGIC - Six tests are far too few for real work. They are enough to show the method.
# MAGIC
# MAGIC ## Read a model card
# MAGIC In the left menu open **Catalog → system → ai**, choose a model and find its **licence**, **context length** and **intended use**.
# MAGIC
# MAGIC ## Try it
# MAGIC Is “Someone copied my PIN” about cards or fraud? If your labels are unclear, the scores mean little. Rewrite the prompt to define each label, then run it again.
# MAGIC
# MAGIC **For the exam:** two models pass → choose the cheaper, faster one. Selling a product → check the licence. Your own test data beats a public leaderboard.
