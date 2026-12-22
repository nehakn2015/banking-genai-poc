# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 11: Improving a prompt and adding context
# MAGIC
# MAGIC Change the cheapest thing first: **prompt → retrieval → different model → fine-tuning.** You will improve one answer in three steps without touching the model.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

question = "Can I pay it off early?"

v1 = question
v2 = f"""You are a helper for Demo Bank customers. Answer in two short sentences, in plain words.
If you don't have the information, say what you need to know.
Question: {question}"""

print("V1, bare question:\n", ask(v1), "\n")
print("V2, role + rules + format:\n", ask(v2))

# COMMAND ----------

# MAGIC %md
# MAGIC V2 sounds better but still can't know what “it” is. The missing piece is **context**. The app knows who is logged in, so it can look up the loan and the matching policy.

# COMMAND ----------

def augmented_prompt(question, customer):
    products = [r["product"] for r in spark.sql(f"SELECT product FROM {DB}.loans WHERE customer = :c", args={"c": customer}).collect()]
    policy = search(f"{question} {' '.join(products)}", k=1)[0][3]
    return f"""You are a helper for Demo Bank customers. Answer in two short sentences, in plain words.
The customer has: {', '.join(products)}.
Policy: {policy}
Question: {question}"""

for customer in ["Mei Lin", "Ben Cole"]:
    p = augmented_prompt(question, customer)
    print(f"=== {customer} ===\n{p}\n\nANSWER: {ask(p)}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reasoning step by step
# MAGIC For a problem with several steps, ask for the steps.

# COMMAND ----------

puzzle = "Income is $118,000. The limit is 5 times income. She owes $420,000 and $12,000. How much more can she borrow?"
print(ask(puzzle + " Work step by step, then give the final number on its own line."))
print("Correct answer:", 118000 * 5 - 432000)

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice
# MAGIC The same question gets a different, correct answer for each customer. The model did not change. The prompt did.
# MAGIC
# MAGIC ## Try it
# MAGIC 1. Mei Lin has a car loan, and the policy does not mention car loans. Does the answer admit that? Add a rule to make it.
# MAGIC 2. Add “Reply as if to a teenager” and compare the tone.
# MAGIC
# MAGIC **For the exam:** wrong tone or length → prompt. Missing facts → add context. Facts that change often → RAG, not fine-tuning.
