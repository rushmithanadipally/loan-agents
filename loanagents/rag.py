"""Chunking plus TF-IDF retrieval. Each chunk keeps a source label for citations."""
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


@dataclass
class Chunk:
    source: str
    index: int
    text: str

    @property
    def cite(self) -> str:
        return f"[{self.source}#{self.index}]"


def chunk_text(source: str, text: str, size: int = 90, overlap: int = 20) -> list[Chunk]:
    words = text.split()
    out, start, i = [], 0, 0
    while start < len(words):
        out.append(Chunk(source, i, " ".join(words[start:start + size])))
        i += 1
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def chunk_paragraphs(source: str, text: str, max_words: int = 120) -> list[Chunk]:
    """One chunk per paragraph (keeps a policy section together); long ones fall back to windows."""
    chunks: list[Chunk] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(para.split()) > max_words:
            for c in chunk_text(source, para, max_words, 20):
                chunks.append(Chunk(source, len(chunks), c.text))
        else:
            chunks.append(Chunk(source, len(chunks), para))
    return chunks


def load_folder(folder: Path, prefix: str = "") -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in sorted(Path(folder).glob("*")):
        if p.suffix in {".txt", ".md"}:
            chunks += chunk_paragraphs(prefix + p.name, p.read_text())
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        scores = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        return [self.chunks[i] for i in scores.argsort()[::-1][:k] if scores[i] > 0]
