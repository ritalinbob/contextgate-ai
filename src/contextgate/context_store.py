"""Permission-aware context store with pre-retrieval RBAC and hybrid scoring."""

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import re

from contextgate.models import KnowledgeChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "could",
        "did", "do", "does", "for", "from", "how", "in", "is", "it", "me",
        "my", "of", "on", "or", "our", "should", "that", "the", "their",
        "they", "this", "to", "was", "we", "what", "when", "where", "which",
        "who", "will", "with", "would", "you", "your",
    }
)


@dataclass(frozen=True)
class RetrievedChunk:
    """Authorized knowledge chunk paired with its hybrid relevance score."""

    chunk: KnowledgeChunk
    score: float


def _tokenize(text: str) -> list[str]:
    tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
    return tokens


def _bigrams(tokens: list[str]) -> list[str]:
    return [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]


def _cosine_similarity(vec_a: Counter[str], vec_b: Counter[str]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    shared = set(vec_a) & set(vec_b)
    if not shared:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in shared)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _parse_markdown_document(path: Path) -> list[KnowledgeChunk]:
    """Parse frontmatter metadata and ## sections into KnowledgeChunk objects."""
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        raise ValueError(f"Missing frontmatter in {path}")
    parts = raw.split("---", maxsplit=2)
    if len(parts) < 3:
        raise ValueError(f"Malformed frontmatter in {path}")

    meta: dict[str, str] = {}
    for line in parts[1].strip().splitlines():
        if ":" in line:
            key, val = line.split(":", maxsplit=1)
            meta[key.strip()] = val.strip()

    doc_id = meta["doc_id"]
    title = meta["title"]
    department = meta["department"]
    allowed_roles = [r.strip() for r in meta["allowed_roles"].split(",") if r.strip()]
    classification = meta.get("classification", "internal")

    body = parts[2].strip()
    sections = [s.strip() for s in re.split(r"(?m)^##\s+", body) if s.strip()]
    chunks: list[KnowledgeChunk] = []
    for idx, section in enumerate(sections, start=1):
        lines = section.splitlines()
        section_title = lines[0].strip()
        section_body = "\n".join(lines[1:]).strip()
        content = f"{section_title}: {section_body}" if section_body else section_title
        chunks.append(
            KnowledgeChunk(
                chunk_id=f"{doc_id}#{idx}",
                doc_id=doc_id,
                title=f"{title} — {section_title}",
                department=department,
                allowed_roles=allowed_roles,
                classification=classification,
                content=content,
            )
        )
    return chunks


class ContextStore:
    """In-memory hybrid BM25 + bigram cosine store with pre-retrieval RBAC."""

    def __init__(self, chunks: list[KnowledgeChunk]) -> None:
        self.chunks = chunks
        self._doc_tokens: list[list[str]] = [
            _tokenize(f"{c.title} {c.content}") for c in chunks
        ]
        self._doc_counters: list[Counter[str]] = [Counter(t) for t in self._doc_tokens]
        self._doc_features: list[Counter[str]] = [
            Counter(t + _bigrams(t)) for t in self._doc_tokens
        ]
        self._avg_len = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 1.0
        )
        self._df: Counter[str] = Counter()
        for counter in self._doc_counters:
            for term in counter:
                self._df[term] += 1

    @classmethod
    def from_directory(cls, corpus_dir: Path) -> "ContextStore":
        """Load and index all Markdown knowledge documents in corpus_dir."""
        chunks: list[KnowledgeChunk] = []
        for path in sorted(corpus_dir.glob("*.md")):
            chunks.extend(_parse_markdown_document(path))
        return cls(chunks)

    def _bm25_score(self, query_tokens: list[str], idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc_len = len(self._doc_tokens[idx]) or 1
        tf_map = self._doc_counters[idx]
        total_docs = max(len(self.chunks), 1)
        score = 0.0
        for term in set(query_tokens):
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / self._avg_len))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        return score

    def search(
        self,
        query: str,
        user_roles: list[str],
        top_k: int = 4,
        min_score: float = 0.15,
    ) -> list[RetrievedChunk]:
        """Filter chunks by caller RBAC roles BEFORE scoring and ranking."""
        caller_roles = set(user_roles)
        if not caller_roles:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []
        query_features = Counter(query_tokens + _bigrams(query_tokens))

        scored: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self.chunks):
            # Deterministic pre-retrieval ACL enforcement
            if not (caller_roles & set(chunk.allowed_roles)):
                continue

            raw_bm25 = self._bm25_score(query_tokens, idx)
            norm_bm25 = raw_bm25 / (raw_bm25 + 2.0) if raw_bm25 > 0.0 else 0.0
            cosine = _cosine_similarity(query_features, self._doc_features[idx])
            unique_q = set(query_tokens)
            matched = unique_q & set(self._doc_tokens[idx])
            coverage = len(matched) / len(unique_q)
            hybrid_score = round((0.70 * norm_bm25 + 0.30 * cosine) * coverage, 4)

            if hybrid_score >= min_score:
                scored.append(RetrievedChunk(chunk=chunk, score=hybrid_score))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
