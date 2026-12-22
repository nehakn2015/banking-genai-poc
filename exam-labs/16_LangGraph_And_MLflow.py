# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 16: LangChain, LangGraph and MLflow
# MAGIC
# MAGIC In Lab 4 you chose and ran the tools by hand. Here LangGraph runs that loop for you, MLflow records it, and ResponsesAgent wraps it for Databricks.

# COMMAND ----------

# MAGIC %pip install -q --upgrade "mlflow[databricks]>=3.14.0" databricks-langchain "langchain==1.2.10" "langgraph==1.0.10" "langgraph-prebuilt==1.0.8" "mcp>=1.24,<2"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## LangChain: a fixed line of steps

# COMMAND ----------

from databricks_langchain import ChatDatabricks
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

llm = ChatDatabricks(endpoint=CHAT_ENDPOINT, temperature=0)
prompt = ChatPromptTemplate.from_messages([("system", "Answer in one sentence from the context.\nContext: {context}"), ("user", "{question}")])

chain = (RunnableLambda(lambda q: {"question": q, "context": "\n".join(h[3] for h in search(q, 2))})
         | prompt | llm | RunnableLambda(lambda m: text_of(m.content)))
print(chain.invoke("How long can I pause repayments?"))

# COMMAND ----------

# MAGIC %md
# MAGIC The `|` sign passes each result to the next step. The path never changes.
# MAGIC
# MAGIC ## LangGraph: a loop that decides
# MAGIC The text under each function name is what the model reads when it chooses.

# COMMAND ----------

import mlflow
from langchain.agents import create_agent
from langchain_core.tools import tool

use_experiment()
mlflow.langchain.autolog()     # records every step from now on

@tool
def get_loans(customer: str) -> str:
    """Look up a customer's loans, balances and annual income by full name."""
    rows = spark.sql(f"SELECT * FROM {DB}.loans WHERE customer = :c", args={"c": customer}).collect()
    return json.dumps([r.asDict() for r in rows])

@tool
def search_policy(question: str) -> str:
    """Search the bank's policy documents for rules, fees and eligibility."""
    return "\n".join(h[3] for h in search(question, 2))

agent = create_agent(model=llm, tools=[get_loans, search_policy],
                     system_prompt="You help bank staff. Use the tools for facts. Never guess a figure.")

result = agent.invoke({"messages": [{"role": "user", "content": "How much does Asha Rao owe in total, and what is the most we could lend her?"}]})
for m in result["messages"]:
    calls = [(c["name"], c["args"]) for c in getattr(m, "tool_calls", None) or []]
    print(f"[{m.type}]", calls or text_of(m.content)[:400])

# COMMAND ----------

# MAGIC %md
# MAGIC Read the output from top to bottom: human → AI asks for a tool → the tool replies → AI answers. A **trace** may also appear below the cell. Open it to see the time of each step.
# MAGIC
# MAGIC ## ResponsesAgent: one wrapper for any framework

# COMMAND ----------

from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

class BankAgent(ResponsesAgent):
    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        messages = [{"role": m.role, "content": text_of(m.content)} for m in request.input]
        out = agent.invoke({"messages": messages})
        return ResponsesAgentResponse(output=[self.create_text_output_item(text=text_of(out["messages"][-1].content), id="msg_1")])

reply = BankAgent().predict({"input": [{"role": "user", "content": "What is the late payment fee?"}]})
print(reply.output[0].content[0]["text"])

# COMMAND ----------

# MAGIC %md
# MAGIC Databricks tools only need `predict`. They don't care whether LangGraph or something else is inside.
# MAGIC
# MAGIC ## Try it
# MAGIC Replace the `search_policy` description with "A tool." Does the agent still use it?
# MAGIC
# MAGIC **For the exam:** fixed steps → LangChain chain. Loops and state → LangGraph. Any framework on Databricks → ResponsesAgent. `autolog()` records but doesn't judge.
