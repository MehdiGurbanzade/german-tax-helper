"""Checks that the numbers in an answer (deadlines, amounts, rates) appear in the law texts it cites.

The citation check only tests that a cited label exists. In our evaluation the small models
wrote "14 days to object" next to a paragraph that says nothing about it, and "seven days"
next to a text that says "am vierten Tage". Numbers are where wrong answers do the most harm,
and they can be compared without an LLM.
"""

import re
from dataclasses import dataclass

from taxhelper.citations import CITATION, paragraph_key

# Paragraph and law references are labels, not facts: "§ 35c", "§ 9 Abs. 1 Nr. 4", "Anlage 2".
REFERENCE = re.compile(r"§§?\s*\d+[a-z]?(?:\s*(?:Abs\.|Absatz|Satz|Nr\.|Nummer)\s*\d+[a-z]?)*|Anlage\s+\d+", re.IGNORECASE)
LIST_MARKER = re.compile(r"(?m)^\s*[*-]*\s*\d+[.)]\s+")
DIGITS = re.compile(r"\d+(?:[ .,]\d{3})*(?:,\d{1,2}|\.\d{1,2})?(?!\d)")
WORD_NUMBERS = {
    "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6, "sieben": 7, "acht": 8, "neun": 9,
    "zehn": 10, "elf": 11, "zwölf": 12, "fünfzehn": 15, "zwanzig": 20, "dreißig": 30,
    "zweiten": 2, "dritten": 3, "vierten": 4, "fünften": 5, "sechsten": 6, "siebten": 7,
    "siebenten": 7, "achten": 8, "zehnten": 10,
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "tenth": 10,
}
WORD = re.compile(r"\b(" + "|".join(sorted(WORD_NUMBERS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
# Years show up in worked examples ("for 2023 ...") and are not legal facts.
YEARS = range(1900, 2101)


@dataclass(frozen=True)
class NumberCheck:
    unsupported: list[str]  # "14 (You have 14 days to object)"

    @property
    def passed(self) -> bool:
        return not self.unsupported


def check_numbers(answer: str, sources: list[dict], user_text: str) -> NumberCheck:
    """Every number before a citation must be in that cited law text (or in the user's own text)."""
    allowed_everywhere = numbers_in(user_text)
    all_source_numbers = numbers_in(" ".join(source["text"] for source in sources))
    unsupported = []
    for segment, citations in _segments(answer):
        if citations:
            allowed = numbers_in(" ".join(_texts_for(citation, sources) for citation in citations))
        else:
            allowed = all_source_numbers
        for number in numbers_in(segment) - allowed - allowed_everywhere:
            unsupported.append(f"{_format(number)} ({_shorten(segment)})")
    return NumberCheck(unsupported=unsupported)


def numbers_in(text: str) -> set[float]:
    text = REFERENCE.sub(" ", CITATION.sub(" ", LIST_MARKER.sub(" ", text)))
    found = {_to_number(match) for match in DIGITS.findall(text)}
    found |= {float(WORD_NUMBERS[word.lower()]) for word in WORD.findall(text)}
    return {number for number in found if number not in YEARS}


def _segments(answer: str) -> list[tuple[str, list[str]]]:
    """Splits the answer into pieces of text, each with the citations that directly follow it."""
    segments = []
    position = 0
    for match in re.finditer(r"(?:\s*\[§[^\]]+\])+", answer):
        text = answer[position:match.start()]
        # Only the last sentence or line before a citation belongs to it.
        text = re.split(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ*])|\n", text)[-1]
        segments.append((text, [citation.strip() for citation in CITATION.findall(match.group(0))]))
        position = match.end()
    segments.append((answer[position:], []))
    return segments


def _texts_for(citation: str, sources: list[dict]) -> str:
    """The cited chunk itself, or all chunks of that paragraph when the model cited it without Abs."""
    exact = [source["text"] for source in sources if source["citation"] == citation]
    if exact:
        return " ".join(exact)
    key = paragraph_key(citation)
    return " ".join(source["text"] for source in sources if paragraph_key(source["citation"]) == key)


def _to_number(text: str) -> float:
    """'1 200', '1.200' and '1,200' are thousands, '0,25' and '0.25' are decimals."""
    text = re.sub(r"[ .,](?=\d{3}(?!\d))", "", text)
    return float(text.replace(",", "."))


def _format(number: float) -> str:
    return str(int(number)) if number.is_integer() else str(number).replace(".", ",")


def _shorten(text: str, limit: int = 80) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"
