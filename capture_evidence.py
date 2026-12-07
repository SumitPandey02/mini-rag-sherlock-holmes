"""Capture validation evidence with full answers and citations.

Runs every predefined + learner question through the pipeline and writes
`mp2_validation.txt`, which the submission guidelines require (generated
answers and source citations available for review).

Usage:
    source .env
    python capture_evidence.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from mp2_rag import DATA_DIR, answer

QUESTION_FILES = ["predefined_questions.jsonl", "learner_questions.jsonl"]
OUTPUT_PATH = DATA_DIR.parent / "mp2_validation.txt"


def load_questions() -> list[dict]:
    questions: list[dict] = []
    for name in QUESTION_FILES:
        path = DATA_DIR / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                questions.append(json.loads(line))
    return questions


def main() -> None:
    questions = load_questions()
    lines: list[str] = [
        "MP2 validation evidence",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Questions: {len(questions)}",
        "",
    ]

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited = {c["source"] for c in result["citations"]}
        source_hit = q["expected_source"] in cited
        hits += int(source_hit)

        answer_lower = result["answer"].lower()
        facts = q.get("expected_facts", [])
        matched = [f for f in facts if f.lower() in answer_lower]

        lines += [
            "=" * 72,
            f"ID: {q['id']}",
            f"Q: {q['question']}",
            "",
            "ANSWER:",
            result["answer"],
            "",
            f"Expected source: {q['expected_source']}",
            f"Source match: {'PASS' if source_hit else 'FAIL'}",
            f"Facts matched: {len(matched)}/{len(facts)}"
            + (f" -> {', '.join(matched)}" if matched else ""),
            f"Latency: {result.get('latency_ms', '?')}ms",
            f"Cost: ${result.get('cost_usd', '?')}",
            "",
            "Citations:",
        ]
        for c in result["citations"]:
            score = c.get("score")
            score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "?"
            lines.append(f"  - {c['title']} — {c['section']} ({c['source']}, score {score_str})")
        lines.append("")

    lines += ["=" * 72, f"Source-match: {hits}/{len(questions)}", ""]
    OUTPUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH} ({len(questions)} questions, source-match {hits}/{len(questions)})")


if __name__ == "__main__":
    main()
