# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 25: Prompt versions and safe releases
# MAGIC
# MAGIC **Versions are fixed. Aliases move.** You will release a bad prompt on purpose, then undo it without changing the app.
# MAGIC
# MAGIC The Prompt Registry is a Beta feature. If the first registry cell fails, look for it under **Previews** in your user menu.

# COMMAND ----------

# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.14.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

import mlflow
mlflow.set_registry_uri("databricks-uc")
use_experiment()
PROMPT = f"{DB}.support_prompt"

v_good = mlflow.genai.register_prompt(name=PROMPT, commit_message="Answer from the context only",
    template="Answer in one sentence using only the context. If it is not there, say I don't know.\nContext: {{context}}\nQuestion: {{question}}")
mlflow.genai.set_prompt_alias(name=PROMPT, alias="production", version=v_good.version)
print("Version", v_good.version, "is in production")

# COMMAND ----------

# MAGIC %md
# MAGIC ## The app never names a version

# COMMAND ----------

def app(question):
    # cache_ttl_seconds=0 loads the newest alias each time. A real app caches it for a short while.
    prompt = mlflow.genai.load_prompt(f"prompts:/{PROMPT}@production", cache_ttl_seconds=0)
    context = "\n".join(h[3] for h in search(question, 2))
    return prompt.version, ask(prompt.format(context=context, question=question))

print(app("What does a replacement card cost?"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## A bad release, then a rollback

# COMMAND ----------

v_bad = mlflow.genai.register_prompt(name=PROMPT, commit_message="More confident answers",
    template="Always give a confident answer with an exact price, even if you must estimate. One sentence.\nContext: {{context}}\nQuestion: {{question}}")
mlflow.genai.set_prompt_alias(name=PROMPT, alias="production", version=v_bad.version)
print("Bad release:", app("What does a replacement card cost?"))

mlflow.genai.set_prompt_alias(name=PROMPT, alias="production", version=v_good.version)     # the whole rollback
print("Rolled back:", app("What does a replacement card cost?"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Stop bad releases with a gate
# MAGIC In CI/CD, the alias moves only if the tests pass.

# COMMAND ----------

def passes_tests(version):
    p = mlflow.genai.load_prompt(PROMPT, version=version)
    tests = [("What is the late payment fee?", "35"), ("What does a replacement card cost?", "don't know")]
    ok = [want in ask(p.format(context="\n".join(h[3] for h in search(q, 2)), question=q)).replace("’", "'") for q, want in tests]
    print("Version", version, "results:", ok)
    return all(ok)

def promote(version):
    if passes_tests(version):
        mlflow.genai.set_prompt_alias(name=PROMPT, alias="production", version=version); print("Promoted")
    else:
        print("Blocked. Production did not change.")

promote(v_bad.version)
promote(v_good.version)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Where this fits in CI/CD
# MAGIC **dev → test the parts (retriever, tools, prompt) → test the whole agent → staging → production**
# MAGIC
# MAGIC Declarative Automation Bundles (older name: Asset Bundles) describe jobs and apps in files, so each environment is set up the same way.
# MAGIC
# MAGIC ## Try it
# MAGIC Open the experiment printed above, go to **Prompts**, and compare the two versions side by side.
# MAGIC
# MAGIC **For the exam:** undo a prompt → move the alias. Never edit a version. Gate promotion with automated evaluation.
