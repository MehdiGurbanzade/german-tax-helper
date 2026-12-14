"""The pipeline for one question:

    search (6 law texts) -> write (LLM) -> check citations (Python) -> judge (LLM) -> answer
                              ^-------- a check fails: write again with the feedback --------|

After MAX_ROUNDS the last answer is kept, so a failing check can't make it loop forever.
"""

import time
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError

from taxhelper.citations import CitationCheck, check_citations
from taxhelper.config import Settings
from taxhelper.laws import LawChunk
from taxhelper.llm import chat
from taxhelper.prompts import ANSWER_INSTRUCTION, JUDGE_INSTRUCTION, REVISION_NOTE
from taxhelper.retrieval import LawRetriever

MAX_ROUNDS = 2
# Small models sometimes keep writing and never stop; the limits cut that off.
# Eight sentences with citations need about 400 tokens; 600 leaves room so no answer is cut short.
MAX_ANSWER_TOKENS = 600
MAX_JUDGE_TOKENS = 300
LANGUAGES = {"de": "German", "en": "English"}


class JudgeVerdict(BaseModel):
    """The JSON the judge must return (structured output with pydantic)."""
    supported: bool = Field(description="True if every statement in the answer is backed by the given law texts")
    problems: str = Field(description="At most two short sentences naming the statements that are not backed; empty if none")


@dataclass
class Answer:
    text: str
    sources: list[LawChunk]
    citations: CitationCheck
    judge: JudgeVerdict | None
    rounds: int
    seconds: float


class TaxHelper:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.retriever = LawRetriever(settings)
        # Taken from the index, so the prompt stays right when LAWS in .env changes.
        self.known_laws = ", ".join(sorted({chunk.law for chunk in self.retriever.chunks}))

    def ask(self, question: str, language_code: str) -> Answer:
        started = time.time()
        sources = self.retriever.search(question, self.settings.top_k)
        sources_text = format_sources(sources)
        feedback = None
        for round_number in range(1, MAX_ROUNDS + 1):
            text = self._write(question, sources_text, LANGUAGES[language_code], feedback)
            citations = check_citations(text, [chunk.citation for chunk in sources])
            if not citations.cited:
                # No citation at all means the model found nothing that fits the question. A second
                # round would only push it to cite a law text that does not answer the question.
                judge = None
                break
            # The judge only runs when the citations are fine: it costs another LLM call.
            judge = self._judge(text, sources_text) if citations.passed else None
            feedback = _feedback(citations, judge)
            if feedback is None:
                break
        return Answer(text=text, sources=sources, citations=citations, judge=judge, rounds=round_number,
                      seconds=time.time() - started)

    def close(self) -> None:
        self.retriever.close()

    def _write(self, question: str, sources_text: str, language: str, feedback: str | None) -> str:
        instruction = ANSWER_INSTRUCTION.format(language=language, sources=sources_text,
                                                known_laws=self.known_laws)
        if feedback:
            instruction += REVISION_NOTE.format(feedback=feedback)
        return chat(self.settings, instruction, question, MAX_ANSWER_TOKENS).strip()

    def _judge(self, answer: str, sources_text: str) -> JudgeVerdict | None:
        """None if the reply is not valid JSON, for example because the token limit cut it off."""
        # Always local: the course server allows about one request per minute, and that one is
        # worth more for writing the answer than for checking it.
        reply = chat(self.settings, JUDGE_INSTRUCTION.format(sources=sources_text), answer,
                     MAX_JUDGE_TOKENS, json_schema=JudgeVerdict.model_json_schema(), use_server=False)
        try:
            return JudgeVerdict.model_validate_json(reply)
        except ValidationError:
            return None


def format_sources(sources: list[LawChunk]) -> str:
    """Each law text gets its label in brackets, the same label the answer has to cite."""
    return "\n\n".join(f"[{chunk.citation}] {chunk.title}\n{chunk.text}" for chunk in sources)


def _feedback(citations: CitationCheck, judge: JudgeVerdict | None) -> str | None:
    """What the model has to fix in the next round, or None if the answer passed.

    An unreadable verdict (None) is no reason to rewrite an answer whose citations are fine.
    """
    if citations.unknown:
        return f"These citations are not in the given law texts: {', '.join(citations.unknown)}. Only cite the listed law texts."
    if judge is not None and not judge.supported:
        return judge.problems or "Some statements are not backed by the law texts."
    return None
