# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 19: Packaging a model with MLflow
# MAGIC
# MAGIC You will wrap plain Python in a **pyfunc** model with steps before and after, save it with a signature, register it in Unity Catalog and give it an alias. **Lab 21 deploys this model.**
# MAGIC
# MAGIC The model uses simple rules and no LLM, so that it deploys on Free Edition and you can follow each step.

# COMMAND ----------

# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.14.0"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

import mlflow, os, tempfile
import pandas as pd

class TicketRouter(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # Runs ONCE, when the model starts. Load slow things here.
        with open(context.artifacts["rules"]) as f:
            self.rules = json.load(f)

    def predict(self, context, model_input, params=None):
        # Runs on EVERY request
        import re
        out = []
        for message in model_input["message"]:
            clean = re.sub(r"\d{6,}", "[NUMBER]", message.strip())                       # before: hide long numbers
            team = next((t for t, words in self.rules.items() if any(x in clean.lower() for x in words)), "other")  # the "model"
            out.append({"team": team, "message_seen": clean, "urgent": team == "fraud"})  # after: tidy the output
        return pd.DataFrame(out)

rules_path = os.path.join(tempfile.mkdtemp(), "rules.json")
with open(rules_path, "w") as f:
    json.dump({"fraud": ["stolen", "did not make"], "loans": ["loan", "borrow", "repay"], "cards": ["card", "pin"]}, f)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Log it: code, files, libraries, example and signature travel together

# COMMAND ----------

from mlflow.models import infer_signature

use_experiment()
mlflow.set_registry_uri("databricks-uc")
name = f"{DB}.ticket_router"
example = pd.DataFrame({"message": ["I want to repay my loan 12345678"]})
output_example = pd.DataFrame([{"team": "loans", "message_seen": "I want to repay my loan [NUMBER]", "urgent": False}])

with mlflow.start_run(run_name="ticket-router"):
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=TicketRouter(),
        artifacts={"rules": rules_path},
        signature=infer_signature(example, output_example),
        input_example=example,
        pip_requirements=[f"mlflow=={mlflow.__version__}", f"pandas=={pd.__version__}"],
        registered_model_name=name,
    )
print("Registered", name, "version", info.registered_model_version)
print(info.signature)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Point an alias at this version, then load the model by alias

# COMMAND ----------

client = mlflow.MlflowClient(registry_uri="databricks-uc")
client.set_registered_model_alias(name, "champion", info.registered_model_version)

model = mlflow.pyfunc.load_model(f"models:/{name}@champion")
display(model.predict(pd.DataFrame({"message": ["My card 4111111111111111 was stolen", "Can I borrow more?", "Hello"]})))

# COMMAND ----------

# The signature catches a wrong request
try:
    model.predict(pd.DataFrame({"text": ["wrong column name"]}))
except Exception as e:
    print("Rejected:", str(e)[:200])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Look around
# MAGIC Open **Catalog → workspace → genai_exam_labs → Models → ticket_router**. Find the version, the alias and the signature.
# MAGIC
# MAGIC ## Try it
# MAGIC Add the word `"mortgage"` to the loan rules and run everything again. You get version 2, and `champion` moves to it.
# MAGIC
# MAGIC **For the exam:** custom steps before or after → pyfunc `predict()`. Load once → `load_context()`. Name in Unity Catalog → `catalog.schema.model`. Production version → alias, not stage.
