# GenAI Engineer Associate: 31 hands-on labs

One notebook for each lesson in the study coach, with the same number. Each lab explains one idea, runs it, and ends with something to try and a tip for the exam. All customers and figures are made up.

## Start

1. In Databricks, open **Workspace**, then **Create → Git folder**.
2. Paste `https://github.com/nehakn2015/banking-genai-poc` and click **Create**. If you already have this folder, open it and click **Pull**. If you don't see `exam-labs`, click the branch name (`main`) and choose the branch `exam-labs`.
3. Open `exam-labs/00_Start_Here`, choose **Serverless** and click **Run all**. Every check should say OK.
4. Open a lab and run it **one cell at a time**, reading as you go.

If a check says PROBLEM, it tells you which name to change in `00_Setup`. Every lab uses that file, so you only change it once.

## Labs

Start with **Application development** and **Assembling and deploying**. Together they are 52% of the exam.

| Lab | Topic | Notes for Free Edition |
|---|---|---|
| **Application development (30%)** | | |
| 11 | Improving prompts and adding context | |
| 12 | Choosing an LLM | Skips models you can't use |
| 13 | Choosing an embedding model | |
| 14 | Finding what is wrong with an answer | |
| 15 | Guardrails | |
| 16 | LangChain, LangGraph and MLflow | Installs packages |
| 17 | Multi-agent systems and Genie | Genie is optional |
| 18 | Evaluation and monitoring | |
| **Assembling and deploying (22%)** | | |
| 19 | Packaging with pyfunc | Installs packages |
| 20 | Vector search | Run Lab 9 first. Uses your existing endpoint |
| 21 | Serving and access | Run Lab 19 first. Deployment is slow |
| 22 | Batch work with `ai_query()` | |
| 23 | Memory | Lakebase is optional |
| 24 | MCP tools | May need a preview turned on |
| 25 | Prompt versions | Beta feature |
| 26 | Databricks Apps | The app stops after 24 hours |
| **Design applications (14%)** | | |
| 1 | Model tasks | |
| 2 | Exact output formats | |
| 3 | Parts of a chain | |
| 4 | Tools and their order | |
| 5 | Agent Bricks | Knowledge Assistant is not on Free Edition, so the lab copies the idea |
| **Data preparation (14%)** | | |
| 6 | Text from files | Installs packages |
| 7 | Cleaning sources | |
| 8 | Chunking | |
| 9 | Chunks to Delta | |
| 10 | Measuring retrieval, reranking | |
| **Governance (8%)** | | |
| 27 | Masking and prompt injection | |
| 28 | Licences and problem text | |
| **Evaluation and monitoring (12%)** | | |
| 29 | Judges | Installs packages. May need another judge model |
| 30 | Traces, scorers and feedback | Installs packages |
| 31 | Monitoring and cost | Uses invented traffic |

## Good to know

- Free Edition has a daily limit. If compute stops, your work is safe and you can continue when the limit resets.
- Model answers change a little between runs, so yours may differ from someone else's.
- Provisioned throughput and Direct Vector Access are not on Free Edition. The labs explain them because the exam asks about them.
- When you finish, run `99_Clean_Up`.
