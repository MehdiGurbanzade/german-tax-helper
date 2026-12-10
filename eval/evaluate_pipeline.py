"""Runs the full pipeline on the test questions and scores retrieval, citations and the judge.

Run:  python -m eval.evaluate_pipeline [--limit N]
Results are saved to eval/results/<LLM_MODEL>.json so different models can be compared.
"""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from taxhelper.config import load_settings
from taxhelper.service import TaxHelper

EVAL_DIR = Path(__file__).parent
QUESTIONS_FILE = EVAL_DIR / "questions.json"
RESULTS_DIR = EVAL_DIR / "results"


def paragraph_of(citation: str) -> str:
    """'§ 9 Abs. 1 EStG' -> '§ 9 EStG', to compare with the expected paragraphs."""
    parts = citation.split()
    return f"{parts[0]} {parts[1]} {parts[-1]}"


def score(item: dict, result) -> dict:
    expected = set(item["expected"])
    retrieved = {paragraph_of(source["citation"]) for source in result.sources}
    cited = {paragraph_of(citation) for citation in result.citation_check.get("cited", [])
             if len(citation.split()) >= 3}
    return {
        "question": item["question"],
        "expected": item["expected"],
        "retrieved_expected": bool(expected & retrieved),
        "cited_expected": bool(expected & cited),
        "citations_ok": not result.citation_check.get("unknown") and bool(result.citation_check.get("cited")),
        "judge_supported": (result.judge or {}).get("supported"),
        "rounds": result.rounds,
        "seconds": round(result.seconds, 1),
        "result": asdict(result),
    }


def summarise(rows: list[dict]) -> dict:
    count = len(rows)
    return {
        "questions": count,
        "retrieval_hit_rate": sum(row["retrieved_expected"] for row in rows) / count,
        "expected_paragraph_cited": sum(row["cited_expected"] for row in rows) / count,
        "citation_check_passed": sum(row["citations_ok"] for row in rows) / count,
        "judge_supported": sum(row["judge_supported"] is True for row in rows) / count,
        "average_rounds": sum(row["rounds"] for row in rows) / count,
        "average_seconds": sum(row["seconds"] for row in rows) / count,
    }


async def main(limit: int | None) -> None:
    settings = load_settings()
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))[:limit]
    helper = TaxHelper(settings)
    rows = []
    for number, item in enumerate(questions, start=1):
        result = await helper.explain(item["question"], item["language"])
        row = score(item, result)
        rows.append(row)
        print(f"{number:2d}/{len(questions)} retrieved={row['retrieved_expected']!s:5} cited={row['cited_expected']!s:5} "
              f"citations_ok={row['citations_ok']!s:5} judge={row['judge_supported']!s:5} "
              f"rounds={row['rounds']} {row['seconds']:5.1f}s  {item['expected']}", flush=True)
    helper.close()

    summary = summarise(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    out_file = RESULTS_DIR / f"{settings.llm_model.replace(':', '_').replace('/', '_')}.json"
    out_file.write_text(json.dumps({"model": settings.llm_model, "summary": summary, "rows": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    asyncio.run(main(parser.parse_args().limit))
