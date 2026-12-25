# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 3: The parts of a chain
# MAGIC
# MAGIC **question → retriever → prompt template → LLM → output parser**
# MAGIC
# MAGIC You will build each part as a small function, then remove one to see why it was there.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

def retriever(question):
    return [f"{title}: {text}" for _, _, title, text in search(question, k=2)]

def prompt_template(question, chunks):
    context = "\n".join(chunks) or "(no context)"
    return f"Answer in one sentence from the context. If it is not there, reply NOT FOUND.\n\nContext:\n{context}\n\nQuestion: {question}"

def output_parser(text):
    return {"answer": text, "found": "NOT FOUND" not in text.upper()}

def chain(question, use_retriever=True):
    chunks = retriever(question) if use_retriever else []
    prompt = prompt_template(question, chunks)
    return output_parser(ask(prompt)), prompt

result, prompt = chain("How much is the late payment fee?")
print("--- What the LLM really receives ---\n", prompt)
print("\n--- What the app receives ---\n", result)

# COMMAND ----------

# Now without the retriever
print(chain("How much is the late payment fee?", use_retriever=False)[0])

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice
# MAGIC The LLM only sees the prompt. It never sees your table. Without the retriever, the fact is not in the prompt.
# MAGIC
# MAGIC ## Try it
# MAGIC Print `retriever("Can I pay my loan off early?")`. Which policy comes first?
# MAGIC
# MAGIC **For the exam:** if the user pastes the text in, you don't need a retriever. If the app needs JSON or a list, you need a parser.
