# Mini-RAG — Sherlock Holmes

A Retrieval-Augmented Generation (RAG) implementation
using OpenAI embeddings, Qdrant and GPT-4o-mini.

## Technology Stack
- Python
- OpenAI text-embedding-3-small
- OpenAI GPT-4o-mini
- Qdrant

## Setup

Install dependencies:

    pip install -r requirements.txt

Configure your environment variables in .env.

## Run

Ingest documents:

    python mp2_rag.py ingest

Ask questions:

    python mp2_rag.py ask

Run validation:

    python mp2_rag.py validate

## Project Structure

- corpus/: Source documents
- data/: Predefined and learner questions
- mp2_rag.py: Main RAG implementation
- mp2_reflection.md: Project reflection
- mp2_validation.txt: Validation evidence