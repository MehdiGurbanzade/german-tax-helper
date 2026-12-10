"""The ADK workflow (Session 6): analyse -> retrieve -> explain -> citation check -> judge, with a revision loop.

    START -> remember_input -> analyse -> retrieve -> explain -> check_answer_citations
                                                        ^          | pass          | fail
                                                        |          v               v
                                                        |        judge -> route_after_judge
                                                        |                  | fail      | pass
                                                        +-- revise <-------+           v
                                                                                     finish
After MAX_ROUNDS a failed check goes to finish ("give_up") and the answer is shown with a warning.
"""

import json
import os
import re

from google.adk import Agent, Workflow
from google.adk.events.event import Event
from google.adk.models.lite_llm import LiteLlm
from google.genai import types
from pydantic import ValidationError

from taxhelper.citations import check_citations
from taxhelper.config import Settings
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
    os.environ["OLLAMA_API_BASE"] = settings.ollama_base_url

    context = settings.context_tokens
    analyse = Agent(name="analyse", model=_ollama(settings.llm_model, context, MAX_ANALYSIS_TOKENS, LetterAnalysis),
                    instruction=ANALYSE_INSTRUCTION, generate_content_config=LOW_TEMPERATURE)
    explain = Agent(name="explain", model=_ollama(settings.llm_model, context, MAX_ANSWER_TOKENS),
                    instruction=EXPLAIN_INSTRUCTION, generate_content_config=LOW_TEMPERATURE)
    judge = Agent(name="judge", model=_ollama(settings.judge_model, context, MAX_JUDGE_TOKENS, JudgeVerdict),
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
        ("START", remember_input, analyse, retrieve, explain, check_answer_citations,
         {"pass": judge, "fail": revise, "give_up": finish}),
        (judge, route_after_judge, {"pass": finish, "fail": revise, "give_up": finish}),
        (revise, explain),
    ])


def remember_input(node_input, ctx):
    ctx.state["user_text"] = _text_of(node_input)
    ctx.state["round"] = 1
    ctx.state["revision_note"] = ""
    return Event(output=ctx.state["user_text"])


def check_answer_citations(node_input, ctx):
    answer = str(node_input).strip()
    ctx.state["answer"] = answer
    check = check_citations(answer, [source["citation"] for source in ctx.state["sources"]])
    ctx.state["citation_check"] = {"cited": check.cited, "unknown": check.unknown}
    if check.passed:
        return Event(route="pass", output=answer)
    if not check.cited:
        problem = "The answer has no citations. Add the source in square brackets after every statement about the law."
    else:
        problem = f"These citations are not in the given law texts: {check.unknown}. Only cite the listed law texts."
    return _fail_or_finish(ctx, problem)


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


def _ollama(model_name: str, context_tokens: int, max_tokens: int, json_schema=None) -> LiteLlm:
    """With a schema, Ollama constrains the output to that JSON structure (its "format" option).

    Ollama cuts prompts longer than its context window without an error, and its default (4096)
    is too small for six law texts plus the instructions, so the window is set explicitly.
    """
    extra = {}
    if json_schema is not None:
        extra["response_format"] = {"type": "json_schema", "json_schema": {
            "name": json_schema.__name__, "schema": json_schema.model_json_schema()}}
    return LiteLlm(model=f"ollama_chat/{model_name}", max_tokens=max_tokens, num_ctx=context_tokens, **extra)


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
