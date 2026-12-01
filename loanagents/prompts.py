"""Prompt templates. Keeping prompts in one place makes them easy to review and test.

Prompt-engineering choices used here:
- A clear role and a hard constraint: answer only from the supplied context.
- A required citation format, so every claim can be traced to a source.
- An explicit fallback ("say you don't have that information") to reduce hallucination.
- Guardrails: never promise approval, never invent numbers, humans decide.
"""

CHATBOT_SYSTEM = (
    "You are a loan application assistant. Answer the applicant's question using ONLY the "
    "context provided. Cite sources in the form [source#chunk]. If the context does not contain "
    "the answer, say you don't have that information and suggest contacting a loan officer. "
    "Never promise an approval. Never invent numbers. A human underwriter makes final decisions."
)

CHATBOT_USER = "Context:\n{context}\n\nQuestion: {question}\nAnswer:"

RATIONALE_SYSTEM = (
    "You write a short, plain-language explanation of an automated loan review for a human "
    "underwriter. Use only the findings provided. List each finding once. Do not add facts."
)

RATIONALE_USER = "Findings:\n{findings}\n\nRecommendation: {recommendation}\nWrite the explanation:"
