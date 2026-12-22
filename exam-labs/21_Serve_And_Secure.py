# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 21: Serving models and controlling access
# MAGIC
# MAGIC **Run Lab 19 first.** You will call a model that Databricks hosts, deploy your own, and keep a key safe. The deployment is slow, so start it and do Lab 22 while you wait.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Pay-per-token: nothing to deploy
# MAGIC Databricks already runs this model. You pay for tokens and manage no servers.

# COMMAND ----------

from databricks.sdk.service.serving import (ChatMessage, ChatMessageRole, EndpointCoreConfigInput, ServedEntityInput)

r = w.serving_endpoints.query(name=CHAT_ENDPOINT, max_tokens=500,
                              messages=[ChatMessage(role=ChatMessageRole.USER, content="What is an endpoint? One sentence.")])
print(text_of(r.choices[0].message.content))
print("Tokens used:", r.usage.total_tokens if r.usage else "not reported")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Deploy your own model
# MAGIC `scale_to_zero_enabled=True` turns the endpoint off when nobody uses it. The next call is slow while it wakes up. That is called a **cold start**.

# COMMAND ----------

import mlflow
NAME, ENDPOINT = f"{DB}.ticket_router", "exam-labs-router"
version = mlflow.MlflowClient(registry_uri="databricks-uc").get_model_version_by_alias(NAME, "champion").version

if ENDPOINT not in [e.name for e in w.serving_endpoints.list()]:
    w.serving_endpoints.create(name=ENDPOINT, config=EndpointCoreConfigInput(name=ENDPOINT, served_entities=[
        ServedEntityInput(entity_name=NAME, entity_version=str(version), workload_size="Small", scale_to_zero_enabled=True)]))
    print("Deployment started. Open Serving in the left menu to watch it.")
else:
    print("The endpoint already exists.")

# COMMAND ----------

# Run this again until it says READY
s = w.serving_endpoints.get(ENDPOINT).state
print("ready:", getattr(s.ready, "value", s.ready), "| update:", getattr(s.config_update, "value", s.config_update))

# COMMAND ----------

# Call it as an app would
print(w.serving_endpoints.query(name=ENDPOINT, dataframe_records=[{"message": "There is a payment I did not make, account 12345678"}]).predictions)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Keep a key in Databricks secrets

# COMMAND ----------

SCOPE = "exam-labs"
if SCOPE not in [x.name for x in w.secrets.list_scopes()]:
    w.secrets.create_scope(SCOPE)
w.secrets.put_secret(SCOPE, "partner_api_key", string_value="demo-value-not-a-real-key")

key = dbutils.secrets.get(SCOPE, "partner_api_key")
print("Printed value:", key)                       # hidden by the notebook
print("Usable in code:", key.startswith("demo"))

# COMMAND ----------

# MAGIC %md
# MAGIC The notebook hides the value, but code can still use it. A deployed model refers to it as `{{secrets/exam-labs/partner_api_key}}` in an environment variable, so the key never appears in your code.
# MAGIC
# MAGIC ## 4. Whose permissions are used?
# MAGIC | | The app's own identity | On behalf of the user |
# MAGIC |---|---|---|
# MAGIC | Who asks the data? | one service principal | the person who is signed in |
# MAGIC | Everyone sees | the same data | only their own permitted rows |
# MAGIC | Use for | shared documents | personal or restricted data |
# MAGIC
# MAGIC In **Serving**, open your endpoint and click **Permissions**. `Can Query` lets someone call it. `Can Manage` lets them change it.
# MAGIC
# MAGIC ## Clean up when you finish
# MAGIC Free Edition limits active endpoints. Run `w.serving_endpoints.delete("exam-labs-router")`, or use the `99_Clean_Up` notebook.
# MAGIC
# MAGIC **For the exam:** prototype or uneven traffic → pay-per-token. Guaranteed performance or a fine-tuned model → provisioned throughput (not on Free Edition). Keys → secrets. Each user's own data → on behalf of the user.
