# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 17: Multi-agent systems and Genie
# MAGIC
# MAGIC Two specialists and one supervisor:
# MAGIC - **Policy agent:** answers from documents (RAG)
# MAGIC - **Data agent:** answers from tables (SQL)
# MAGIC - **Supervisor:** decides who should answer

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# MAGIC %md
# MAGIC ## Why you need two kinds of agent
# MAGIC Ask a **document search** to add up a table, and compare it with SQL.

# COMMAND ----------

loan_docs = [(str(l[0]), l[1], f"{l[1]} has a {l[2]} with a balance of {l[3]}") for l in LOANS]
print("Vector search:", rag("What is the total of all loan balances?", k=2, docs=loan_docs))
print("SQL          :", spark.sql(f"SELECT sum(balance) AS s FROM {DB}.loans").first()["s"])

# COMMAND ----------

# MAGIC %md
# MAGIC Vector search returned two similar rows and could not see the rest. Totals need SQL.
# MAGIC
# MAGIC ## Connect Genie (about 3 minutes)
# MAGIC 1. In the left menu open **Genie** and create a new space. It may be called a Genie agent.
# MAGIC 2. Add the table `workspace.genai_exam_labs.loans` and save.
# MAGIC 3. Copy the ID from the browser address. It is the long code after `/rooms/` or `/spaces/`.
# MAGIC 4. Paste it into the **genie_space_id** box at the top of this notebook.
# MAGIC
# MAGIC If you skip this, the lab uses a simple stand-in that writes SQL with the LLM.

# COMMAND ----------

# Create a text widget for the user to paste their Genie space ID
dbutils.widgets.text("genie_space_id", "01f1fff598841af0b65fcb21a61ea62d")
SPACE_ID = dbutils.widgets.get("genie_space_id").strip()

def data_agent(question):
    """Answer a data question using Genie (if configured) or a stand-in LLM SQL generator."""
    if SPACE_ID:
        # Use the Genie Conversation API to send the question and wait for a response
        msg = w.genie.start_conversation_and_wait(SPACE_ID, question)
        # Extract any text attachments from the response
        parts = [a.text.content for a in msg.attachments or [] if a.text]
        # Extract the SQL query if Genie generated one
        sql = next((a.query.query for a in msg.attachments or [] if a.query), None)
    else:
        # Fallback: ask the LLM to write a SQL query when no Genie space is configured
        parts, sql = [], ask_struct(f"""Write one Databricks SQL SELECT query for the question.
Table {DB}.loans has the columns loan_id, customer, product, balance, annual_income.
Question: {question}""", "sql:STRING").get("sql")
    if sql:
        # Safety check: only allow SELECT/WITH queries to prevent data modification
        if not re.match(r"(?is)^\s*(select|with)\b", sql):
            return "Refused: only SELECT queries may run."
        # Execute the query and collect up to 20 rows as dictionaries
        rows = [r.asDict() for r in spark.sql(sql.rstrip().rstrip(";")).limit(20).collect()]
        parts += [f"SQL: {sql}", f"Result: {rows}"]
    return "\n".join(parts)

# Show which backend is active and run a sample question
print("Using", "Genie" if SPACE_ID else "the stand-in")
print(data_agent("What is the total balance for each product?"))

# COMMAND ----------

def supervisor(question):
    route = ask_struct(f"""Choose who should answer.
data: figures, totals or facts about customers and loans in tables
policy: rules, fees, help options and how things work
both: needs a figure and a rule
Question: {question}""", "agent:STRING").get("agent", "policy").lower()
    notes = []
    if route in ("data", "both"):
        notes.append("DATA:\n" + data_agent(question))
    if route in ("policy", "both"):
        notes.append("POLICY:\n" + "\n".join(h[3] for h in search(question, 2)))
    return route, ask(f"Answer briefly from these notes only.\n{chr(10).join(notes)}\nQuestion: {question}")

for q in ["What is the average loan balance?", "What help is there if I miss a payment?",
          "What is Ben Cole's income, and what is the most we lend against it?"]:
    route, answer = supervisor(q)
    print(f"Q: {q}\n   sent to: {route}\n   A: {answer}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC Ask a question that should go to nobody, such as “Tell me a joke”. Then add a `none` route.
# MAGIC
# MAGIC **For the exam:** natural-language questions over tables → Genie. Documents → RAG or Knowledge Assistant. Both → a supervisor. An app that calls Genie uses the **Genie Conversation API**, which is what `start_conversation_and_wait` does.
