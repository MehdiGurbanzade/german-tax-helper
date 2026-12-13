"""The ADK workflow (Session 6): analyse -> retrieve -> explain -> hard checks -> judge, with a revision loop.

    START -> remember_input -> analyse -> retrieve -> explain -> check_answer -> judge -> route_after_judge -> finish

check_answer (citations and numbers, in Python) and route_after_judge (the LLM judge) both send a
failed answer to revise, which runs explain again with the feedback. After MAX_ROUNDS a failed check
goes to finish ("give_up") and the answer is shown with a warning.
"""

import json
import re

from google.adk import Agent, Workflow
from google.adk.events.event import Event
from google.genai import types
from pydantic import ValidationError

from taxhelper.citations import CitationCheck, check_citations
from taxhelper.config import Settings
from taxhelper.models import build_model
from taxhelper.numbers import NumberCheck, check_numbers
from taxhelper.prompts import ANALYSE_INSTRUCTION, EXPLAIN_INSTRUCTION, JUDGE_INSTRUCTION, REVISION_NOTE
from taxhelper.retrieval import LawRetriever
from taxhelper.schemas import JudgeVerdict, LetterAnalysis

MAX_ROUNDS = 2
# Letters can be long; the embedding model and BM25 work better on the start of the text
# plus the LLM's search queries than on several pages at once.
MAX_QUERY_CHARS = 1000
# Small models sometimes keep writing and never close the JSON (we saw 9 500 characters that
# ended in Chinese). A token limit stops that, and the JSON is parsed by us, not by ADK, so a
# broken answer falls back to defaults instead of crashing the whole workflow.
MAX_ANALYSIS_TOKENS = 600
MAX_JUDGE_TOKENS = 300
MAX_ANSWER_TOKENS = 900


LOW_TEMPERATURE = types.GenerateContentConfig(temperature=0.2)


def build_workflow(settings: Settings, retriever: LawRetriever) -> Workflow:
    analyse = Agent(name="analyse", model=build_model(settings.llm_model, settings, MAX_ANALYSIS_TOKENS, LetterAnalysis),
                    instruction=ANALYSE_INSTRUCTION, generate_content_config=LOW_TEMPERATURE)
    explain = Agent(name="explain", model=build_model(settings.llm_model, settings, MAX_ANSWER_TOKENS),
                    instruction=EXPLAIN_INSTRUCTION, generate_content_config=LOW_TEMPERATURE)
    judge = Agent(name="judge", model=build_model(settings.judge_model, settings, MAX_JUDGE_TOKENS, JudgeVerdict),
                  instruction=JUDGE_INSTRUCTION, generate_content_config=LOW_TEMPERATURE)

    def retrieve(node_input, ctx):
        analysis = _parse(LetterAnalysis, node_input)
        ctx.state["analysis"] = analysis
        ctx.state["analysis_summary"] = analysis.get("summary", "")
        hits = retriever.search(ctx.state["user_text"][:MAX_QUERY_CHARS], settings.top_k,
                                extra_queries=analysis.get("search_queries", []))
        ctx.state["sources"] = [{"citation": hit.chunk.citation, "title": hit.chunk.title, "text": hit.chunk.text}
                                for hit in hits]
        ctx.state["sources_text"] = _format_sources(ctx.state["sources"])
        return Event(output=ctx.state["user_text"])

    return Workflow(name="TaxHelper", edges=[
        ("START", remember_input, analyse, retrieve, explain, check_answer,
         {"pass": judge, "fail": revise, "give_up": finish}),
        (judge, route_after_judge, {"pass": finish, "fail": revise, "give_up": finish}),
        (revise, explain),
    ])


def remember_input(node_input, ctx):
    ctx.state["user_text"] = _text_of(node_input)
    ctx.state["round"] = 1
    ctx.state["revision_note"] = ""
    return Event(output=ctx.state["user_text"])


def check_answer(node_input, ctx):
    """Checks without an LLM: every citation and every number must come from the retrieved law texts."""
    answer = str(node_input).strip()
    ctx.state["answer"] = answer
    citations = check_citations(answer, [source["citation"] for source in ctx.state["sources"]])
    numbers = check_numbers(answer, ctx.state["sources"], ctx.state["user_text"])
    ctx.state["citation_check"] = {"cited": citations.cited, "unknown": citations.unknown}
    ctx.state["number_check"] = {"unsupported": numbers.unsupported}
    problem = _check_feedback(citations, numbers)
    if problem is None:
        return Event(route="pass", output=answer)
    return _fail_or_finish(ctx, problem)


def _check_feedback(citations: CitationCheck, numbers: NumberCheck) -> str | None:
    """What the model has to fix in the next round, or None if both checks passed."""
    if not citations.cited:
        return "The answer has no citations. Add the source in square brackets after every statement about the law."
    if citations.unknown:
        return f"These citations are not in the given law texts: {citations.unknown}. Only cite the listed law texts."
    if not numbers.passed:
        return (f"These numbers are not in the law text you cited: {numbers.unsupported}. Take every "
                "deadline, amount and rate word for word from the cited law text. If no law text "
                "names the number, say that the texts do not answer this point.")
    return None


def route_after_judge(node_input, ctx):
    verdict = _parse(JudgeVerdict, node_input)
    if not verdict:
        # An unreadable verdict is no reason to rewrite a citation-checked answer.
        ctx.state["judge"] = {"supported": None, "problems": "judge answer could not be read"}
        return Event(route="pass", output=ctx.state["answer"])
    ctx.state["judge"] = verdict
    if verdict["supported"]:
        return Event(route="pass", output=ctx.state["answer"])
    return _fail_or_finish(ctx, verdict.get("problems") or "Some statements are not backed by the law texts.")


def revise(node_input, ctx):
    ctx.state["round"] += 1
    ctx.state["revision_note"] = REVISION_NOTE.format(feedback=ctx.state["feedback"])
    return Event(output=ctx.state["user_text"])


def finish(node_input, ctx):
    return Event(output=ctx.state["answer"])


def _fail_or_finish(ctx, problem: str) -> Event:
    """After MAX_ROUNDS we stop and show the last answer with a warning instead of looping forever."""
    ctx.state["feedback"] = problem
    if ctx.state["round"] < MAX_ROUNDS:
        return Event(route="fail", output=problem)
    ctx.state["warning"] = problem
    return Event(route="give_up", output=ctx.state["answer"])


def _format_sources(sources: list[dict]) -> str:
    return "\n\n".join(f"[{source['citation']}] {source['title']}\n{source['text']}" for source in sources)


def _text_of(node_input) -> str:
    """START passes a Content object, later nodes pass strings."""
    if hasattr(node_input, "parts"):
        return "".join(part.text or "" for part in node_input.parts)
    return str(node_input)


def _parse(schema, node_input) -> dict:
    """Validates the LLM's JSON with the pydantic schema; returns {} if it is broken."""
    match = re.search(r"\{.*\}", _text_of(node_input), re.DOTALL)
    if not match:
        return {}
    try:
        return schema.model_validate(json.loads(match.group(0))).model_dump()
    except (json.JSONDecodeError, ValidationError):
        return {}
