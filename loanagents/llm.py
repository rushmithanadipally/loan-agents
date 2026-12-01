"""LLM access behind one small interface.

OpenAILLM is used when OPENAI_API_KEY is set. OfflineLLM is a deterministic fallback so the
project runs and tests pass without network access or a key.
"""
import os
import re


class OfflineLLM:
    name = "offline"

    def complete(self, system: str, user: str) -> str:
        if "Findings:" in user:  # rationale task: restate findings
            findings = user.split("Findings:\n", 1)[1].split("\n\nRecommendation:")[0]
            rec = user.rsplit("Recommendation:", 1)[1].split("\n")[0].strip()
            return f"Recommendation: {rec}. " + " ".join(l.lstrip("- ").strip() for l in findings.splitlines() if l.strip())
        return self._extractive(user)

    @staticmethod
    def _extractive(user: str) -> str:
        context = user.split("Context:\n", 1)[1].split("\n\nQuestion:")[0]
        question = user.rsplit("Question:", 1)[1].split("\nAnswer:")[0]
        stop = {"the", "a", "an", "of", "is", "are", "how", "what", "do", "does", "to", "in", "for", "and", "i", "my", "can", "me"}
        norm = lambda s: {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in stop}
        qw = norm(question)
        review = re.search(r"(\[review/report#0\])\s*(.*?)(?=\n\n\[|\Z)", context, re.S)
        if review and re.search(r"\b(my|why|result|status|decision|declin\w*|approv\w*|refer\w*)\b", question, re.I):
            body = review.group(2).replace("\n", " ").replace("Review result. ", "")
            return f"{body} {review.group(1)}"
        best = []
        for block in context.split("\n\n"):
            m = re.match(r"(\[[^\]]+\])\s*(.*)", block, re.S)
            cite, body = (m.group(1), m.group(2)) if m else ("", block)
            body = re.sub(r"(?m)^#+ .*$", "", body)  # drop markdown headings
            sents = re.split(r"(?<=[.!?])\s+", body.replace("\n", " ").strip())
            merged = []  # keep an FAQ question together with its answer
            for sent in sents:
                if merged and merged[-1].endswith("?"):
                    merged[-1] += " " + sent
                else:
                    merged.append(sent)
            for sent in merged:
                score = len(qw & norm(sent))
                if score:
                    best.append((score, sent.strip(), cite))
        best.sort(key=lambda t: -t[0])
        if not best:
            return "I don't have that information. Please contact a loan officer."
        return " ".join(f"{s} {c}".strip() for _, s, c in best[:2])


class OpenAILLM:
    def __init__(self, model: str = "gpt-4o-mini"):
        from openai import OpenAI
        self.client, self.model, self.name = OpenAI(), model, f"openai:{model}"

    def complete(self, system: str, user: str) -> str:
        r = self.client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return r.choices[0].message.content.strip()


def get_llm():
    return OpenAILLM() if os.environ.get("OPENAI_API_KEY") else OfflineLLM()
