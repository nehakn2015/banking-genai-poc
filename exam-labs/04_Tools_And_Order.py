# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 4: Tools, and the order to use them
# MAGIC
# MAGIC The LLM **chooses** a tool. Your code **runs** it. You will see both halves separately.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

def get_loans(customer):
    rows = spark.sql(f"SELECT * FROM {DB}.loans WHERE customer = :c", args={"c": customer}).collect()
    return [r.asDict() for r in rows]

def check_eligibility(income, new_amount, existing):
    limit = income * 5
    return {"limit": limit, "total": existing + new_amount, "eligible": existing + new_amount <= limit}

GOOD = {"get_loans": "Look up a customer's existing loans, balances and income by name.",
        "search_policy": "Search bank policy documents for rules, fees and help options.",
        "none": "Use when no tool is needed, such as a greeting.",
        "block_card": "Block a customer's card."
        }
BAD = {"get_loans": "Gets data.", "search_policy": "Gets information.", "none": "Other."}

def choose_tool(question, descriptions):
    listing = "\n".join(f"- {k}: {v}" for k, v in descriptions.items())
    return ask_struct(f"Choose one tool for the question.\n{listing}\nQuestion: {question}", "tool:STRING, customer:STRING")

def block_card(customer):
    return ask_struct(f"Block {customer}'s card.", "customer:STRING")

for q in ["What does Ben Cole owe?", "Is there a charge for paying late?", "Good morning!", "Asha lost her card"]:
    print(q, "\n   clear descriptions:", choose_tool(q, GOOD), "\n   poor descriptions :", choose_tool(q, BAD))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Order matters
# MAGIC “Can Asha Rao borrow $50,000 more?” The check needs her income and balances, so the lookup must run first.

# COMMAND ----------

question = "Can Asha Rao borrow $50,000 more?"
loans = get_loans("Asha Rao")                                             # 1. gather facts
check = check_eligibility(loans[0]["annual_income"], 50000, sum(l["balance"] for l in loans))  # 2. apply the rule
print(loans, "\n", check)
print(ask(f"Question: {question}\nFacts: {check}\nAnswer in one sentence, using only the facts."))  # 3. explain

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice
# MAGIC - The first cell only returns a tool **name**. Nothing ran until your code called the function.
# MAGIC - The maths is done by Python. The LLM only explains it.
# MAGIC
# MAGIC ## Try it
# MAGIC Add a tool called `block_card` with a clear description, and ask “I lost my card”.
# MAGIC
# MAGIC **For the exam:** wrong tool chosen → improve the descriptions first. Knowledge tools run before action tools.
