"""Structured outputs the LLM steps must return (Session 2: structured output with pydantic)."""

from pydantic import BaseModel, Field


class LetterAnalysis(BaseModel):
    document_type: str = Field(description="What the text is, e.g. 'Steuerbescheid', 'Mahnung', 'question about deductions'")
    authority: str = Field(description="Who sent the letter, e.g. 'Finanzamt'; empty if it is a question")
    summary: str = Field(description="One or two sentences: what is this about, in the answer language")
    deadlines: list[str] = Field(description="Every deadline or date in the text that the person must act on")
    amounts: list[str] = Field(description="Every money amount in the text with what it is for")
    legal_terms: list[str] = Field(description="German legal terms that describe the situation, e.g. 'Verspätungszuschlag', 'Einspruch'")
    search_queries: list[str] = Field(description="Two to four short German search queries to find the relevant law paragraphs")


class JudgeVerdict(BaseModel):
    supported: bool = Field(description="True if every statement in the answer is backed by the given law texts")
    problems: str = Field(description="At most two short sentences naming the statements that are not backed; empty if none")
