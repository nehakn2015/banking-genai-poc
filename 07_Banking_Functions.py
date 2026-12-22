# Databricks notebook source
# MAGIC %md
# MAGIC # Banking Functions
# MAGIC
# MAGIC Create banking business functions (e.g. balance lookup, transaction search, loan eligibility) for the AI agent to call.

# COMMAND ----------

# DBTITLE 1,From LLM to agent - tools
# MAGIC %md
# MAGIC ## Why tools?
# MAGIC
# MAGIC RAG answers questions about *documents*. But customers also ask things that need *live data*: "What loans do I have?", "Am I eligible for a $700k loan?" An LLM can't query your tables - and if you let it guess, it **hallucinates**.
# MAGIC
# MAGIC The fix: give the model **tools** - plain Python functions with descriptions. In notebook 07 an agent will read those descriptions and decide which function to call. The quality of the *description* is what makes the right tool get picked.

# COMMAND ----------

# DBTITLE 1,Define banking tool functions
from pyspark.sql.functions import col


def get_customer_loans(customer_name):
    """Look up all loans for a customer by their full name."""
    df = spark.read.table("workspace.banking_genai.loan_summary").filter(
        col("customer_name") == customer_name
    )
    return [row.asDict() for row in df.collect()]


def get_collateral(loan_id):
    """List the properties securing a loan, by loan id."""
    df = spark.read.table("workspace.default.banking_collateral").filter(
        col("loan_id") == loan_id
    )
    return [row.asDict() for row in df.collect()]


def check_loan_eligibility(annual_income, loan_amount):
    """Check whether a customer with a given annual income is eligible for a loan amount.

    Business rule: maximum borrowing is 5x annual income.
    """
    max_borrowable = annual_income * 5
    return {
        "eligible": loan_amount <= max_borrowable,
        "max_borrowable": max_borrowable,
    }


print("Functions defined")

# COMMAND ----------

# DBTITLE 1,Test the functions
print("John Smith's loans:")
print(get_customer_loans("John Smith"))

print("\nCollateral for loan 2001:")
print(get_collateral(2001))

print("\nEligibility - income 150k, loan 700k:")
print(check_loan_eligibility(150000, 700000))

print("\nEligibility - income 150k, loan 900k:")
print(check_loan_eligibility(150000, 900000))

# COMMAND ----------

# DBTITLE 1,The tool registry concept
# MAGIC %md
# MAGIC ## The tool registry
# MAGIC
# MAGIC Each tool is just a name + description + callable. In the next notebook the LLM sees the names and descriptions and returns the tool it wants to call (plus arguments) - we then run the real Python function and feed the result back.
# MAGIC
# MAGIC Good descriptions are specific about **when** to use the tool and **what arguments** it needs.

# COMMAND ----------

# DBTITLE 1,Build the tool registry
import json

tools = [
    {
        "name": "get_customer_loans",
        "description": "Look up all loans for a customer by their full name, e.g. 'John Smith'.",
        "function": get_customer_loans,
    },
    {
        "name": "get_collateral",
        "description": "List the properties securing a loan. Requires a numeric loan id, e.g. 2001.",
        "function": get_collateral,
    },
    {
        "name": "check_loan_eligibility",
        "description": "Check if a customer with a given annual income is eligible for a loan amount. Requires annual_income and loan_amount as numbers.",
        "function": check_loan_eligibility,
    },
]

# What the LLM will see - descriptions, not code
print(json.dumps([{k: v for k, v in t.items() if k != "function"} for t in tools], indent=2))

# COMMAND ----------

# DBTITLE 1,Recap
# MAGIC %md
# MAGIC ## Recap
# MAGIC
# MAGIC * Tools are Python functions grounded in real Delta tables - no hallucinated balances
# MAGIC * Descriptions are the model's only guide when choosing a tool
# MAGIC * A registry makes tools discoverable by name and description
# MAGIC
# MAGIC Next: [07_Banking_AI_Agent] - combine these tools with RAG into an agent.