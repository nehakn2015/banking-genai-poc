# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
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

print(f"The chat endpoint is: {CHAT_ENDPOINT}")
print(f"The model is: {MODEL}")

# Connect to the chat model served on Databricks (temperature=0 for deterministic answers)
llm = ChatDatabricks(endpoint=CHAT_ENDPOINT, temperature=0)

# Define a prompt template with a system message that grounds answers in context
prompt = ChatPromptTemplate.from_messages([("system", "Answer in one sentence from the context.\nContext: {context}"), ("user", "{question}")])

# Build a chain: question → retrieve context via search → fill prompt → call LLM → extract text
chain = (RunnableLambda(lambda q: {"question": q, "context": "\n".join(h[3] for h in search(q, 2))})  # step 1: search for top-2 relevant passages
         | prompt   # step 2: inject context and question into the prompt template
         | llm      # step 3: send the prompt to the LLM
         | RunnableLambda(lambda m: text_of(m.content)))  # step 4: extract plain text from the response

# Run the chain end-to-end with a sample question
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

use_experiment()               # set the MLflow experiment for tracking
mlflow.langchain.autolog()     # records every step from now on

# Define a tool that queries the loans table for a given customer
@tool
def get_loans(customer: str) -> str:
    """Look up a customer's loans, balances and annual income by full name."""
    rows = spark.sql(f"SELECT * FROM {DB}.loans WHERE customer = :c", args={"c": customer}).collect()
    return json.dumps([r.asDict() for r in rows])  # return results as a JSON string

# Define a tool that searches the bank's policy documents
@tool
def search_policy(question: str) -> str:
    """Search the bank's policy documents for rules, fees and eligibility."""
    return "\n".join(h[3] for h in search(question, 2))  # return top-2 matching passages

# Create an agent that can reason over both tools, guided by a system prompt
agent = create_agent(model=llm, tools=[get_loans, search_policy],
                     system_prompt="You help bank staff. Use the tools for facts. Never guess a figure.")

# Invoke the agent with a user question — LangGraph runs the tool-calling loop automatically
result = agent.invoke({"messages": [{"role": "user", "content": "How much does Asha Rao owe in total, and what is the most we could lend her?"}]})

# Print each message in the conversation: human → AI tool calls → tool replies → final answer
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

# COMMAND ----------

# DBTITLE 1,Notes: LangChain vs LangGraph
# MAGIC %md
# MAGIC ## Notes: LangChain vs LangGraph
# MAGIC
# MAGIC ### LangChain
# MAGIC A library of building blocks for LLM apps: model wrappers (`ChatDatabricks`), prompt templates (`ChatPromptTemplate`), tools (`@tool`), retrievers and output parsers. You join them with `|` (LCEL, the LangChain Expression Language) into a **chain**.
# MAGIC
# MAGIC * **Shape:** a straight line. Input → step 1 → step 2 → output. The same steps run every time.
# MAGIC * **In this lab:** retrieve context → fill prompt → call LLM → extract text.
# MAGIC * **Why use it:** you don't hand-write API calls, prompt formatting or parsing. You can swap the model (for example change `CHAT_ENDPOINT`) without rewriting the rest. Every step has the same interface: `invoke`, `batch` and `stream`.
# MAGIC
# MAGIC ### LangGraph
# MAGIC A framework, built on LangChain, for apps that **loop and branch**. You describe a **graph**:
# MAGIC * **State:** shared data passed between steps (here, the list of `messages`).
# MAGIC * **Nodes:** steps that read and update the state (for example "call the LLM" or "run a tool").
# MAGIC * **Edges:** which node runs next. **Conditional edges** let the model's output decide, for example "tool call requested → run tool, otherwise → finish".
# MAGIC
# MAGIC * **Shape:** a loop. The model can call tools many times, in any order, until it has an answer.
# MAGIC * **In this lab:** `create_agent` builds this graph for you. The model calls `get_loans`, then `search_policy`, then answers.
# MAGIC * **Why use it:** agents, multi-step reasoning, retries, human approval steps, memory across turns (checkpointing) and multi-agent setups. These are hard to build cleanly with a plain chain.
# MAGIC
# MAGIC ### Key differences
# MAGIC
# MAGIC | | LangChain chain | LangGraph |
# MAGIC | --- | --- | --- |
# MAGIC | Flow | Fixed, one direction | Loops and branches |
# MAGIC | Who decides the next step | You, when you write the code | The model or your logic at runtime |
# MAGIC | State | Passed from step to step only | Shared state object, can be saved (checkpointed) |
# MAGIC | Typical use | RAG Q&A, summarise, classify, extract | Tool-calling agents, multi-step workflows |
# MAGIC | Predictability | High: same path, easy to test | Lower: the path varies, so tracing matters |
# MAGIC | Cost and latency | One LLM call per run (usually) | Several LLM calls per run |
# MAGIC
# MAGIC ### When to choose which
# MAGIC * **The steps are known in advance** → LangChain chain. It's simpler, cheaper and easier to test.
# MAGIC * **The model must choose tools, repeat steps or keep state** → LangGraph.
# MAGIC * **They aren't rivals:** LangGraph nodes often contain LangChain pieces (the same `llm` and `@tool` functions are used in both cells above).
# MAGIC
# MAGIC ### Where MLflow and ResponsesAgent fit
# MAGIC * `mlflow.langchain.autolog()` traces both chains and graphs, so you can see each LLM call and tool call with its timing. This matters most for LangGraph, where the path changes from run to run.
# MAGIC * `ResponsesAgent` wraps either one behind a standard `predict` interface, so you can log, evaluate and deploy it on Databricks Model Serving regardless of the framework inside.
