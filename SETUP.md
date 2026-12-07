# mini-rag-sherlock-holmes — Setup

## 1) Environment

```bash
cd mini-rag-sherlock-holmes
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Configure credentials

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=<your key>
# Optional: QDRANT_URL / QDRANT_API_KEY (if unset, a local qdrant_data/ store is used)
source .env
```

## 3) Run

```bash
python mp2_rag.py ingest     # build the collection (run once)
python mp2_rag.py ask        # interactive Q&A
python mp2_rag.py validate   # run predefined/learner question checks
```
