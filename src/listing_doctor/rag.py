"""Policy search (the "R" in RAG).

Policy notes are split into chunks with a LangChain text splitter, then
searched with BM25 keyword ranking. BM25 needs no embedding model or API key.
The policy agent sends the best chunks to Claude as context.
"""

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import PrivateAttr
from rank_bm25 import BM25Okapi

from listing_doctor.config import data_dir

STOPWORDS = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "so",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "too",
        "up",
        "was",
        "we",
        "will",
        "with",
        "you",
        "your",
        "not",
        "no",
        "all",
        "any",
        "each",
        "more",
        "most",
        "other",
        "some",
        "very",
    ]
)


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9#%]+(?:\.[0-9]+)?", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25PolicyRetriever(BaseRetriever):
    """Returns up to k chunks. Chunks scoring under `min_ratio` of the best one are dropped,
    so a clean listing does not pull in unrelated policy notes."""

    docs: list[Document]
    k: int = 3
    min_ratio: float = 0.35
    _bm25: Any = PrivateAttr()

    def model_post_init(self, context: Any) -> None:
        self._bm25 = BM25Okapi([_tokens(d.page_content) for d in self.docs])

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        scores = self._bm25.get_scores(_tokens(query))
        ranked = sorted(zip(scores, self.docs, strict=True), key=lambda pair: pair[0], reverse=True)
        if not ranked or ranked[0][0] <= 0:
            return []
        cutoff = ranked[0][0] * self.min_ratio
        return [doc for score, doc in ranked[: self.k] if score >= cutoff]


def load_policy_docs(policy_dir: Path) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = []
    for path in sorted(policy_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        docs += splitter.create_documents([path.read_text()], metadatas=[{"source": path.name}])
    return docs


@lru_cache(maxsize=4)
def _retriever_for(policy_dir: str, k: int) -> BM25PolicyRetriever:
    return BM25PolicyRetriever(docs=load_policy_docs(Path(policy_dir)), k=k)


def get_retriever(k: int = 3) -> BM25PolicyRetriever:
    return _retriever_for(str(data_dir() / "policies"), k)


def format_docs(docs: list[Document]) -> str:
    """Policy chunks as prompt text, each tagged with its source file."""
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs) or "(none found)"


def policy_context(query: str, must_include: set[str], k: int = 3) -> list[Document]:
    """Hybrid retrieval: chunks from policy files that rule checks already point to,
    plus the best BM25 matches for the listing text."""
    retriever = get_retriever(k)
    docs = [d for d in retriever.docs if d.metadata["source"] in must_include]
    docs += [d for d in retriever.invoke(query) if d not in docs]
    return docs
