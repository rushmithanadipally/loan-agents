# Loan Agents: AI Agent System for Loan Application Review

A multi-agent loan-processing demo in Python. Specialist agents review an application's documents, verify income, assess risk and produce a recommendation with a full audit trail. A RAG chatbot answers applicant questions from the lending policy and the applicant's own case. An MCP server exposes everything as tools for AI clients.

All data in `data/` is fictional. The system only recommends. A human underwriter makes every final decision.

## What each part does

| Piece | File | What it does |
|---|---|---|
| Document review agent | `loanagents/agents.py` | Checks the four required documents and the signature |
| Income agent | `loanagents/agents.py` | Compares stated income to the pay stub (10% tolerance) |
| Risk agent | `loanagents/agents.py` | Credit score bands, DTI including the new payment, loan cap |
| Decision agent | `loanagents/agents.py` | Combines findings into: approve, refer to underwriter, decline, incomplete |
| Orchestrator | `loanagents/orchestrator.py` | Runs agents in order, stops early if documents are missing |
| RAG | `loanagents/rag.py` | Paragraph chunking and TF-IDF retrieval with source labels |
| Chatbot | `loanagents/chatbot.py` | Retrieves from policy, applicant files and the review result, answers with citations |
| Prompts | `loanagents/prompts.py` | Prompt templates with guardrails (context-only, cite sources, never promise approval) |
| LLM layer | `loanagents/llm.py` | OpenAI when `OPENAI_API_KEY` is set, deterministic offline fallback otherwise |
| Tools | `loanagents/tools.py` | Loan payment and DTI math (never left to the LLM) |
| MCP server | `loanagents/mcp_server.py` | Exposes the system as MCP tools |

## Design decisions

- **Rules and math are code, language is the LLM.** Eligibility rules and arithmetic are deterministic and testable. The LLM only writes explanations and chat answers. This is how you keep an AI system auditable in a regulated domain.
- **Human in the loop.** Output is a recommendation with reasons, never a final decision.
- **Grounded answers.** The chatbot answers only from retrieved context and cites `[source#chunk]`. If nothing relevant is found it says so.
- **Works offline.** The default offline provider makes tests deterministic and the demo runnable with no key.
- **Path safety.** The MCP tools reject applicant names that try to escape the data folder.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                             # 9 tests
```

## Run

```bash
python -m loanagents.cli review data/applicants/jane_doe          # approve
python -m loanagents.cli review data/applicants/sam_incomplete    # incomplete
python -m loanagents.cli review data/applicants/riley_highdebt    # decline
python -m loanagents.cli chat data/applicants/riley_highdebt "Why was my application declined?"
python -m loanagents.cli chat data/applicants/jane_doe            # interactive
export OPENAI_API_KEY=sk-...                                      # optional, LLM-written answers
```

## MCP server

```bash
python -m loanagents.mcp_server
```

Tools: `list_applicants`, `review_application`, `ask_about_application`, `calculate_payment_and_dti`, `get_lending_policy`. To use it from Claude Desktop, add to its MCP config:

```json
{"mcpServers": {"loan-agents": {"command": "/full/path/to/.venv/bin/python", "args": ["-m", "loanagents.mcp_server"], "cwd": "/full/path/to/loan-agents"}}}
```

## Limitations (be upfront about these)

- Demo-scale: plain-text sample documents, a fictional policy, simple rules. No real credit data, no PDF parsing, no fairness or compliance review.
- Retrieval is TF-IDF keyword matching, not embeddings.
- The offline LLM is extractive, so answers are quoted sentences rather than fluent prose. The OpenAI path is optional and untested without a key.
- "Agents" here are specialist components in a fixed pipeline, not autonomous planners.

## Next steps

- Embedding retrieval and PDF/OCR ingestion.
- Let an LLM agent choose which tools to call (tool-calling loop) instead of a fixed pipeline.
- Evaluation set for chatbot answers, bias testing on decisions, and a small web UI.
