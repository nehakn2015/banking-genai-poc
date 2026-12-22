# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 26: Giving users an interface
# MAGIC
# MAGIC You will deploy a small web page for your bank assistant with **Databricks Apps**. The code is in the `bank_app` folder next to this notebook. Open `app.py` and read it first, it is short.
# MAGIC
# MAGIC **browser → app backend (has its own identity) → model endpoint**
# MAGIC
# MAGIC The browser never receives a token.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create the app, and let it query the model
# MAGIC The app gets its own service principal. The `resources` part gives that identity **Can Query** on one endpoint and nothing else. That is least privilege.

# COMMAND ----------

import os
from databricks.sdk.service.apps import App, AppDeployment, AppResource, AppResourceServingEndpoint, AppResourceServingEndpointServingEndpointPermission as Perm

APP = "exam-labs-bank-app"
source = os.path.join(os.getcwd(), "bank_app")      # the folder next to this notebook
print("App code:", source, "| found:", os.path.exists(source))

resource = AppResource(name="llm", serving_endpoint=AppResourceServingEndpoint(name=CHAT_ENDPOINT, permission=Perm.CAN_QUERY))
if APP not in [a.name for a in w.apps.list()]:
    w.apps.create_and_wait(App(name=APP, description="Exam lab 26", resources=[resource]))
print("App created")

# COMMAND ----------

d = w.apps.deploy_and_wait(app_name=APP, app_deployment=AppDeployment(source_code_path=source))
print("Deployment:", d.status.state if d.status else "unknown")
print("Open this address:", w.apps.get(APP).url)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Look around
# MAGIC 1. Open the address in a private browser window. It asks you to sign in, and you wrote no code for that.
# MAGIC 2. In **Compute → Apps**, open the app and look at its **resources**, **permissions** and **logs**.
# MAGIC 3. If the page shows an error, the logs tell you why.
# MAGIC
# MAGIC On Free Edition an app stops after 24 hours. You can start it again. Stop it when you finish: `w.apps.stop("exam-labs-bank-app")`.
# MAGIC
# MAGIC ## Which interface?
# MAGIC | Users | Choose |
# MAGIC |---|---|
# MAGIC | Staff who need a secure web page | Databricks Apps |
# MAGIC | People who already work in chat | Slack or Teams |
# MAGIC | Experts who rate answers | MLflow Review App |
# MAGIC | You, trying a prompt | AI Playground |
# MAGIC
# MAGIC ## Try it
# MAGIC Change the title in `bank_app/app.py` and run the deploy cell again.
# MAGIC
# MAGIC **For the exam:** any answer that puts a token in the browser or the code is wrong.
