# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Start here: check your workspace
# MAGIC
# MAGIC Choose **Serverless** and click **Run all**. Every line should say OK. If one says PROBLEM, copy the message, because it tells you what to change.
# MAGIC
# MAGIC Then open Lab 11 (Application development), or Lab 1 to go in order.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

def check(name, action):
    try:
        print("OK      ", name, "->", str(action())[:120])
    except Exception as e:
        print("PROBLEM ", name, "->", str(e)[:400])

check("Lab tables", lambda: f"{spark.table(f'{DB}.policies').count()} policies, {spark.table(f'{DB}.loans').count()} loans")
check("Model from SQL (MODEL)", lambda: ask("Say hello to a student who is preparing for an exam. One short sentence."))
def fixed_fields():
    result = ask_struct("The late fee is $35.", "fee:DOUBLE")
    if result.get("fee") is None:
        raise ValueError(f"expected a fee field, got {result}")
    return result
check("Fixed fields", fixed_fields)
check("Embeddings (EMBED_MODEL)", lambda: f"{len(embed(['hello'])[0])} numbers")
check("Search and answer", lambda: rag("What is the late payment fee?"))

def chat_endpoint():
    from databricks.sdk.service.serving import ChatMessage, ChatMessageRole
    r = w.serving_endpoints.query(name=CHAT_ENDPOINT, max_tokens=300, messages=[ChatMessage(role=ChatMessageRole.USER, content="Say OK")])
    return text_of(r.choices[0].message.content)
check("Model endpoint (CHAT_ENDPOINT), for labs 16, 21 and 26", chat_endpoint)
