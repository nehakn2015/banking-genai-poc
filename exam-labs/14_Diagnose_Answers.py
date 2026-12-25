# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 14: Spotting what is wrong with an answer
# MAGIC
# MAGIC Always read the answer **next to the retrieved text**. Two questions tell you what to fix:
# MAGIC 1. Did the right text arrive? If not, fix **retrieval or the source**.
# MAGIC 2. It arrived, but the answer is wrong? Fix the **prompt or model**.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# Each case pairs a question, retrieved context, and LLM answer
cases = [
    # A: context is correct, but the answer contradicts it (generation problem)
    {"name": "A", "question": "What is the late fee?", "context": "The late payment fee is $35.", "answer": "The late fee is $50."},
    # B: wrong context retrieved, answer happens to be correct but unsupported (retrieval problem)
    {"name": "B", "question": "What is the late fee?", "context": "Never share your PIN.", "answer": "The late fee is $35."},
    # C: correct context and correct answer (fine)
    {"name": "C", "question": "What is the late fee?", "context": "The late payment fee is $35.", "answer": "The late fee is $35."},
    # D: context covers both parts of the question, but the answer only addresses one (incomplete)
    {"name": "D", "question": "What is the late fee, and when does it apply?", "context": "The late payment fee is $35. It applies after 7 days.", "answer": "The late fee is $35."},
]
for c in cases:
    print(f"{c['name']}: context = {c['context']}\n   answer  = {c['answer']}\n")

# COMMAND ----------

# MAGIC %md
# MAGIC **Stop here.** For each case, decide: retrieval problem, generation problem, incomplete, or fine? Then run the next cell.

# COMMAND ----------

def diagnose(c):
    r = ask_struct(f"""Check this answer strictly.
Question: {c['question']}\nContext: {c['context']}\nAnswer: {c['answer']}
context_has_answer: does the context contain the information needed to answer the question?
answer_supported: is every claim in the answer stated in the context?
answer_complete: does the answer cover every part of the question?""",
        "context_has_answer:BOOLEAN, answer_supported:BOOLEAN, answer_complete:BOOLEAN")
    if not r.get("context_has_answer"):
        fix = "RETRIEVAL: search, chunks or source"
    elif not r.get("answer_supported"):
        fix = "GENERATION: prompt or model"
    elif not r.get("answer_complete"):
        fix = "INCOMPLETE: ask the prompt to cover every part"
    else:
        fix = "Fine"
    return fix, r

for c in cases:
    print(c["name"], *diagnose(c))

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice
# MAGIC Case B is the surprising one. The answer happens to be **true**, but the context doesn't support it. The model used something from outside your documents, so next time it may be wrong.
# MAGIC
# MAGIC ## Reduce hallucination with one instruction

# COMMAND ----------

context = "The late payment fee is $35."
q = "What is the fee for a replacement card?"
print("No rule  :", ask(f"Context: {context}\nQuestion: {q}\nGive a fee."))
print("With rule:", ask(f"Answer only from the context. If it is not there, say \"I don't know\".\nContext: {context}\nQuestion: {q}"))

# NOTE: Both answers essentially say "I don't know" — neither hallucinates a replacement-card fee.
# Without the rule the model *might* guess or pull from general knowledge, but here
# the context simply has no replacement-card fee, so both responses decline.
# The key difference: the rule **guarantees** the model declines;
# without it, the model *may* decline but could also hallucinate on a different run.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC Add case E, where the **context itself** is out of date and the answer repeats it. The check says "Fine". Only ground truth can catch this (Lab 29).
# MAGIC
# MAGIC **For the exam:** good context and bad answer → prompt or LLM. Useless context → retrieval. Claim not in the context → hallucination.
