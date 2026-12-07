"""MP2 · Mini-RAG
====================================

You'll build a complete RAG pipeline over the Sherlock Holmes corpus in this
file. Fill in every TODO. The reference solution is ~250 lines, but yours can
be shorter or longer — what matters is that it works end-to-end.

Pipeline you're building:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence (once you've filled in the TODOs):
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl

Tip: get the CORE pipeline working FIRST (Steps 1-7 below), THEN come back to
polish and add your 3 questions. Don't try to perfect each step before moving
on — you'll learn more from a rough end-to-end loop than a polished half.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
QDRANT_PATH       = Path(__file__).parent / "qdrant_data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters

# Load .env if present; exported shell variables still take precedence.
load_dotenv(override=False)

openai = OpenAI()
if os.environ.get("QDRANT_URL"):
    qdrant = QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ.get("QDRANT_API_KEY"),
    )
else:
    qdrant = QdrantClient(path=str(QDRANT_PATH))


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in the corpus directory.

    Returns a list of dicts, each with: source (filename), title (first line),
    and text (full content).
    """
    docs: list[dict[str, Any]] = []
    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        title = next((line.strip() for line in text.splitlines() if line.strip()), path.stem)
        docs.append({"source": path.name, "title": title, "text": text})
    return docs


# ─── Step 2: Chunk each document ────────────────────────────────────────

def _is_section_header(line: str) -> bool:
    """Heuristic: a short line without terminal punctuation is a header."""
    return len(line) <= 70 and not line.endswith((".", "!", "?", ":", ",", ";"))


def _paragraphs_with_offsets(text: str) -> list[tuple[int, str]]:
    """Return (start_offset, paragraph_text) for each blank-line separated block."""
    pattern = re.compile(r"[^\n](?:.*?)(?=\n\s*\n|\Z)", re.DOTALL)
    return [(match.start(), match.group().strip()) for match in pattern.finditer(text)]


def _section_at(offset: int, headers: list[tuple[int, str]]) -> str:
    """Return the nearest preceding header for a character offset."""
    section = headers[0][1]
    for header_offset, header in headers:
        if header_offset > offset:
            break
        section = header
    return section


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Hybrid chunker: W7 sliding windows, each tagged with its section header.

    Windows are TARGET_CHUNK_SIZE characters stepping CHUNK_OVERLAP characters,
    exactly like W7's chunk_text. Before slicing, section headers are located by
    offset so every resulting chunk carries the nearest preceding header.
    """
    text = doc["text"]
    headers: list[tuple[int, str]] = [(0, doc["title"])]
    for start, block in _paragraphs_with_offsets(text):
        if block != doc["title"] and "\n" not in block and _is_section_header(block):
            headers.append((start, block))

    step = TARGET_CHUNK_SIZE - CHUNK_OVERLAP
    chunks: list[dict[str, Any]] = []
    for start in range(0, len(text), step):
        window = text[start:start + TARGET_CHUNK_SIZE].strip()
        if not window:
            continue
        chunks.append(
            {
                "source": doc["source"],
                "title": doc["title"],
                "section": _section_at(start, headers),
                "text": window,
            }
        )
    return chunks


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors (same order as inputs).
    """
    vectors: list[list[float]] = []
    batch_size = 100
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        response = openai.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Create (or recreate) the Qdrant collection."""
    vectors_config = VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
    if hasattr(qdrant, "recreate_collection"):
        qdrant.recreate_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=vectors_config,
        )
    else:
        if qdrant.collection_exists(COLLECTION_NAME):
            qdrant.delete_collection(COLLECTION_NAME)
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=vectors_config,
        )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert into Qdrant."""
    vectors = embed_texts([chunk["text"] for chunk in chunks])
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload=chunk,
        )
        for chunk, vector in zip(chunks, vectors)
    ]
    batch_size = 100
    for start in range(0, len(points), batch_size):
        qdrant.upsert(collection_name=COLLECTION_NAME, points=points[start:start + batch_size])


# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve top-k chunks for a query."""
    query_vector = embed_texts([query])[0]
    if hasattr(qdrant, "query_points"):
        hits = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=k,
            with_payload=True,
        ).points
    else:  # older qdrant-client fallback
        hits = qdrant.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=k,
            with_payload=True,
        )
    results: list[dict[str, Any]] = []
    for hit in hits:
        payload = hit.payload or {}
        results.append({**payload, "score": hit.score})
    return results


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call LLM, return result."""
    started = time.perf_counter()
    chunks = retrieve(question, k=k)

    context = "\n\n".join(
        f"[Source: {chunk['title']} — {chunk['section']}]\n{chunk['text']}"
        for chunk in chunks
    )
    user_message = (
        f"<retrieved_context>\n{context}\n</retrieved_context>\n\n"
        f"Question: {question}"
    )
    completion = openai.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0,
    )
    answer_text = completion.choices[0].message.content or ""
    usage = completion.usage
    cost_usd = (
        (usage.prompt_tokens * 0.15 + usage.completion_tokens * 0.60) / 1_000_000
        if usage
        else 0.0
    )

    citations: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for chunk in chunks:
        key = (chunk["source"], chunk["section"])
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "source": chunk["source"],
                "title": chunk["title"],
                "section": chunk["section"],
                "score": chunk.get("score"),
            }
        )

    return {
        "question": question,
        "answer": answer_text,
        "citations": citations,
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "cost_usd": round(cost_usd, 6),
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    finally:
        qdrant.close()