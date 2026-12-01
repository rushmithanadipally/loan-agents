"""RAG chatbot for applicant Q&A.

Retrieves from the lending policy, the applicant's own documents, and the review report, then
asks the LLM to answer only from that context with citations.
"""
import re
from pathlib import Path

from . import prompts
from .llm import get_llm
from .orchestrator import process_application
from .rag import Chunk, Retriever, load_folder

PERSONAL = re.compile(r"\b(my|why|result|status|decision|declin\w*|approv\w*|refer\w*)\b", re.I)
POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"


class ApplicantChatbot:
    def __init__(self, applicant_folder: str, llm=None, policy_dir: Path = POLICY_DIR):
        self.llm = llm or get_llm()
        chunks = load_folder(policy_dir, "policy/")
        chunks += load_folder(Path(applicant_folder), "applicant/")
        report = process_application(applicant_folder, self.llm)
        summary = "Review result. " + " ".join(t["message"] for t in report["trace"])
        self.review_chunk = Chunk("review/report", 0, summary)
        chunks.append(self.review_chunk)
        self.report = report
        self.retriever = Retriever(chunks)

    def ask(self, question: str, k: int = 3) -> str:
        hits = self.retriever.search(question, k)
        if PERSONAL.search(question) and self.review_chunk not in hits:
            hits.insert(0, self.review_chunk)  # questions about "my application" need the review result
        if not hits:
            return "I don't have that information. Please contact a loan officer."
        context = "\n\n".join(f"{c.cite} {c.text}" for c in hits)
        return self.llm.complete(prompts.CHATBOT_SYSTEM, prompts.CHATBOT_USER.format(context=context, question=question))
