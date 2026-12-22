# Databricks notebook source
# MAGIC %md
# MAGIC # Banking AI Agent
# MAGIC
# MAGIC Build a banking AI agent that combines the RAG retriever and banking functions to answer customer questions with tools.

# COMMAND ----------

# DBTITLE 1,What is an agent
# MAGIC %md
# MAGIC ## What is an agent?
# MAGIC
# MAGIC A chatbot answers with what it already knows. An **agent** is an LLM in a loop that can *act*:
# MAGIC
# MAGIC 1. **Understand** the user's question
# MAGIC 2. **Decide** which tool to call (or none) - a database lookup, a policy search, or just a direct answer
# MAGIC 3. **Execute** the real function and get real results
# MAGIC 4. **Answer** using those results - grounded, not hallucinated
# MAGIC
# MAGIC We now have both ingredients: banking tools (notebook 06) and policy retrieval (notebook 05). This notebook combines them into a small agent.

# COMMAND ----------

# DBTITLE 1,Import the tools from notebook 06
# MAGIC %run ./07_Banking_Functions
# MAGIC
# MAGIC print(f"Loaded {len(tools)} tools: {[t['name'] for t in tools]}")

# COMMAND ----------

# DBTITLE 1,Add policy retrieval
# MAGIC %md
# MAGIC ## Add policy retrieval
# MAGIC
# MAGIC The agent also needs the policy knowledge from our Vector Search index (notebook 05). We define a small helper that returns the most relevant policy chunks for a question - this is the "RAG half" of the agent.

# COMMAND ----------

# DBTITLE 1,Define policy retrieval helper
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
INDEX_NAME = "workspace.banking_genai.doc_chunks_index"


def retrieve_policy(question, num_chunks=4):
    """Retrieve the most relevant policy chunks for a question."""
    results = w.vector_search_indexes.query_index(
        index_name=INDEX_NAME,
        columns=["title", "chunk_to_retrieve"],
        query_text=question,
        num_results=num_chunks,
    )
    return "\n\n".join(f"{row[0]}: {row[1]}" for row in results.result.data_array)

# COMMAND ----------

# DBTITLE 1,The agent loop
# MAGIC %md
# MAGIC ## Step 1 - the routing decision
# MAGIC
# MAGIC We ask the model to pick a tool, giving it only the **names and descriptions** from our registry. `responseFormat` forces the answer into a typed STRUCT, so we get reliable machine-readable output instead of free text. Unused fields simply come back NULL.

# COMMAND ----------

# DBTITLE 1,Define the router
MODEL = "system.ai.gpt-oss-20b"  # replace with a model from your workspace's listing if needed

TOOL_NAMES = [t["name"] for t in tools]

ROUTING_DDL = ("STRUCT<routing:STRUCT<tool:STRING, customer_name:STRING, "
               "loan_id:BIGINT, annual_income:DOUBLE, loan_amount:DOUBLE>>")


def route_question(question):
    """Ask the model which tool to call, with structured output.

    This endpoint accepts only ONE top-level field in responseFormat, so the
    fields are wrapped in a single `routing` struct. ai_query then returns the
    structured answer as a JSON string, which from_json parses back to a struct.
    """
    tool_descriptions = "\n".join(f"- {t['name']}: {t['description']}" for t in tools)
    prompt = (
        "You are a router for a banking assistant. Choose the single best action for the customer's question.\n\n"
        f"Available tools:\n{tool_descriptions}\n"
        "If no tool is needed (it's a general banking policy question), choose 'none'.\n\n"
        "Also extract the arguments the chosen tool needs (leave others null).\n"
        f"Question: {question}"
    )
    escaped = prompt.replace("'", "''")
    df = spark.sql(
        f"SELECT from_json(ai_query('{MODEL}', '{escaped}', "
        f"responseFormat => '{ROUTING_DDL}', "
        "modelParameters => named_struct('temperature', 0)), "
        f"'{ROUTING_DDL}').routing AS routing"
    )
    return df.first()["routing"]

# COMMAND ----------

# DBTITLE 1,Define the full agent
def agent_answer(question):
    """Agent loop: route to a tool (or RAG), execute, then generate a grounded answer."""
    routing = route_question(question)
    tool_name = routing["tool"]

    # --- Step 2: execute the chosen tool ---
    tool_result = None
    if tool_name in TOOL_NAMES:
        fn = next(t["function"] for t in tools if t["name"] == tool_name)
        if tool_name == "get_customer_loans":
            tool_result = fn(routing["customer_name"])
        elif tool_name == "get_collateral":
            tool_result = fn(int(routing["loan_id"]))
        elif tool_name == "check_loan_eligibility":
            tool_result = fn(routing["annual_income"], routing["loan_amount"])
        print(f"[agent] called tool: {tool_name} -> {tool_result}")

    # --- Step 3: gather context and generate the final answer ---
    policy_context = retrieve_policy(question)
    prompt = (
        "You are a helpful banking assistant. Answer the customer's question.\n"
        "Use the tool result if present, and the policy context if relevant. "
        "If neither contains the answer, say you don't know.\n\n"
        f"Tool called: {tool_name}\nTool result: {tool_result}\n\n"
        f"Policy context:\n{policy_context}\n\n"
        f"Question: {question}\nAnswer:"
    )
    escaped = prompt.replace("'", "''")
    return spark.sql(f"SELECT ai_query('{MODEL}', '{escaped}') AS answer").first()["answer"]

# COMMAND ----------

# DBTITLE 1,Try the agent
questions = [
    "What loans does John Smith have?",                    # -> database tool
    "I earn $150,000 a year. Can I borrow $700,000?",      # -> eligibility tool
    "What help is available if I can't make my repayments?",  # -> policy RAG
]

for q in questions:
    print("Q:", q)
    print("A:", agent_answer(q))
    print("=" * 60)

# COMMAND ----------

# DBTITLE 1,Recap and next steps
# MAGIC %md
# MAGIC ## Recap
# MAGIC
# MAGIC * An agent = LLM + tools + retrieval, in a loop
# MAGIC * Structured output (`responseFormat`) makes the model's routing decision machine-readable
# MAGIC * Tools return **real data**; RAG returns **real policy text** - the answer stays grounded
# MAGIC
# MAGIC You built the whole stack: data → Delta → documents → embeddings → RAG → tools → agent. Production systems use the same ideas with frameworks like the Mosaic AI Agent framework (tools as Pydantic schemas, MLflow tracing) - and the final notebook, [08_MLflow_Evaluation], shows how to measure whether your agent's answers are actually good.