"""Runs the whole pipeline on the test questions and scores search, citations, key facts and the judge.

The citation check and the judge can both pass a wrong deadline, so facts_correct compares
the answer with facts taken from the law text (must_contain / must_not_contain in questions.json).

Run:  python -m eval.evaluate_pipeline [--limit N] [--questions eval/holdout_questions.json] [--tag NAME]
Results are saved to eval/results/<LLM_MODEL>[_<questions file>][_<tag>].json so runs can be compared.
holdout_questions.json is only run at the end: changing prompts because of it would make its score meaningless.
"""

import argparse
import json
import re
from pathlib import Path

from taxhelper.config import load_settings
from taxhelper.pipeline import Answer, TaxHelper

EVAL_DIR = Path(__file__).parent
QUESTIONS_FILE = EVAL_DIR / "questions.json"
RESULTS_DIR = EVAL_DIR / "results"


def paragraph_of(citation: str) -> str:
    """'§ 9 Abs. 1 EStG' -> '§ 9 EStG', to compare with the expected paragraphs."""
    parts = citation.split()
    return f"{parts[0]} {parts[1]} {parts[-1]}"


def facts_correct(item: dict, answer: str) -> bool:
    """All must_contain patterns are in the answer and no must_not_contain pattern is."""
    def found(pattern):
        return re.search(pattern, answer, re.IGNORECASE) is not None
    return (all(found(pattern) for pattern in item.get("must_contain", []))
            and not any(found(pattern) for pattern in item.get("must_not_contain", [])))


def score(item: dict, answer: Answer) -> dict:
    expected = set(item["expected"])
    retrieved = {f"{chunk.section} {chunk.law}" for chunk in answer.sources}
    cited = {paragraph_of(citation) for citation in answer.citations.cited if len(citation.split()) >= 3}
    return {
        "question": item["question"],
        "expected": item["expected"],
        "retrieved_expected": bool(expected & retrieved),
        "cited_expected": bool(expected & cited),
        "facts_correct": facts_correct(item, answer.text),
        "citations_ok": answer.citations.passed,
        "judge_supported": answer.judge.supported if answer.judge else None,
        "rounds": answer.rounds,
        "seconds": round(answer.seconds, 1),
        "answer": answer.text,
        "sources": [chunk.citation for chunk in answer.sources],
    }


def summarise(rows: list[dict]) -> dict:
    count = len(rows)
    return {
        "questions": count,
        "retrieval_hit_rate": sum(row["retrieved_expected"] for row in rows) / count,
        "expected_paragraph_cited": sum(row["cited_expected"] for row in rows) / count,
        "facts_correct": sum(row["facts_correct"] for row in rows) / count,
        "citation_check_passed": sum(row["citations_ok"] for row in rows) / count,
        "judge_supported": sum(row["judge_supported"] is True for row in rows) / count,
        "average_rounds": sum(row["rounds"] for row in rows) / count,
        "average_seconds": sum(row["seconds"] for row in rows) / count,
    }


def main(limit: int | None, questions_file: Path, tag: str | None) -> None:
    settings = load_settings()
    questions = json.loads(questions_file.read_text(encoding="utf-8"))[:limit]
    helper = TaxHelper(settings)
    rows = []
    for number, item in enumerate(questions, start=1):
        row = score(item, helper.ask(item["question"], item["language"]))
        rows.append(row)
        print(f"{number:2d}/{len(questions)} retrieved={row['retrieved_expected']!s:5} cited={row['cited_expected']!s:5} "
              f"facts={row['facts_correct']!s:5} citations_ok={row['citations_ok']!s:5} "
              f"judge={row['judge_supported']!s:5} rounds={row['rounds']} {row['seconds']:5.1f}s  {item['expected']}",
              flush=True)
    helper.close()

    summary = summarise(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    name = settings.llm_model.replace(":", "_").replace("/", "_")
    if questions_file.name != QUESTIONS_FILE.name:
        name += f"_{questions_file.stem}"
    if tag:
        name += f"_{tag}"
    out_file = RESULTS_DIR / f"{name}.json"
    out_file.write_text(json.dumps({"model": settings.llm_model, "summary": summary, "rows": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE, help="question file to run")
    parser.add_argument("--tag", default=None, help="added to the result file name")
    args = parser.parse_args()
    main(args.limit, args.questions, args.tag)
