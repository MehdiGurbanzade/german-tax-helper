"""Checks whether the expected paragraph is among the retrieved chunks for each test question.

Run:  python -m eval.evaluate_retrieval
"""

import json
from pathlib import Path

from taxhelper.config import load_settings
from taxhelper.retrieval import LawRetriever

QUESTIONS_FILE = Path(__file__).parent / "questions.json"


def first_relevant_rank(retrieved: list[str], expected: set[str]) -> int | None:
    for rank, section in enumerate(retrieved, start=1):
        if section in expected:
            return rank
    return None


def main() -> None:
    settings = load_settings()
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    retriever = LawRetriever(settings)

    hits, reciprocal_ranks = 0, []
    for item in questions:
        found = retriever.search(item["question"], settings.top_k)
        # Compare on paragraph level: "§ 9 Abs. 1 EStG" counts as "§ 9 EStG".
        sections = [f"{hit.chunk.section} {hit.chunk.law}" for hit in found]
        rank = first_relevant_rank(sections, set(item["expected"]))
        hits += rank is not None
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        status = f"rank {rank}" if rank else "MISS  "
        print(f"{status:7s} {item['expected']} <- {item['question'][:70]}")
        if not rank:
            print(f"        got: {sections}")

    retriever.close()
    print(f"\nrecall@{settings.top_k}: {hits / len(questions):.2f}   MRR: {sum(reciprocal_ranks) / len(questions):.2f}")


if __name__ == "__main__":
    main()
