# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 24: MCP, a standard plug for tools
# MAGIC
# MAGIC You will make one governed tool in Unity Catalog, then use it through a **managed MCP server** that Databricks runs. You host nothing.

# COMMAND ----------

# MAGIC %pip install -q --upgrade databricks-mcp "mcp>=1.24,<2" nest_asyncio

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Make the tool
# MAGIC The comments are important. They are what an agent reads when it chooses.

# COMMAND ----------

spark.sql(f"""CREATE OR REPLACE FUNCTION {DB}.max_loan(
  annual_income DOUBLE COMMENT 'Gross annual income in dollars',
  existing_debt DOUBLE COMMENT 'Total of current loan balances in dollars')
RETURNS DOUBLE
COMMENT 'Returns how much more a customer can borrow under the rule of 5 times income.'
RETURN greatest(0, annual_income * 5 - existing_debt)""")
display(spark.sql(f"SELECT {DB}.max_loan(118000, 432000) AS can_borrow"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Ask the managed MCP server what tools it has
# MAGIC This is the point of MCP: the client **discovers** the tool, its description and its inputs. You did not write any of that here.

# COMMAND ----------

import nest_asyncio; nest_asyncio.apply()
from databricks_mcp import DatabricksMCPClient

url = f"{w.config.host.rstrip('/')}/api/2.0/mcp/functions/{CATALOG}/{SCHEMA}/max_loan"
mcp = DatabricksMCPClient(server_url=url, workspace_client=w)
try:
    tools = mcp.list_tools()
    for t in tools:
        print("Name       :", t.name, "\nDescription:", t.description, "\nInputs     :", json.dumps(t.inputSchema, indent=1))
except Exception as e:
    tools = []
    print("The MCP server did not answer. In your user menu open Previews and look for Managed MCP Servers.\n", str(e)[:300])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. The model fills in the inputs, MCP runs the tool

# COMMAND ----------

if tools:
    question = "Income is 118,000 and current loans total 432,000. How much more can we lend?"
    args = ask_struct(f"Tool: {tools[0].description}\nFill in its inputs for this question: {question}", "annual_income:DOUBLE, existing_debt:DOUBLE")
    print("Inputs chosen by the model:", args)
    result = mcp.call_tool(tools[0].name, args)
    print("Result from MCP           :", "".join(c.text for c in result.content))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Which kind of server?
# MAGIC | Situation | Choose |
# MAGIC |---|---|
# MAGIC | Databricks data: functions, vector search, Genie, SQL | **Managed** |
# MAGIC | Another company already runs a server | **External**, with its key kept safely in Databricks |
# MAGIC | Your own private system, and nothing exists | **Custom**, hosted on Databricks Apps |
# MAGIC
# MAGIC ## Try it
# MAGIC Create a second function in the same schema, then remove `/max_loan` from the end of the URL. How many tools do you see now?
# MAGIC
# MAGIC **For the exam:** choose managed first, then external, then custom. Unity Catalog permissions still apply: a user needs `EXECUTE` on the function.
