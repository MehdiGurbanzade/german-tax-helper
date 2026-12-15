"""Finds the [§ ...] citations in an answer and checks them against the retrieved law texts."""

import re
from dataclasses import dataclass

# Text in square brackets that starts with §, for example [§ 17 Abs. 1 BMG].
CITATION = re.compile(r"\[(§[^\]]+)\]")
# The law is the last word. Models sometimes put the Absatz after it ("§ 17 BMG (1)"), so a
# trailing "(1)" is allowed.
SECTION_AND_LAW = re.compile(r"§\s*(\d+[a-z]?).*?([A-ZÄÖÜ][A-Za-zÄÖÜäöü]+)\s*(?:\(\d+[a-z]?\))?\s*$")
# "Abs. 3" -> "3"
ABSATZ = re.compile(r"Abs\.\s*(\d+[a-z]?)")


@dataclass(frozen=True)
class CitationCheck:
    cited: list[str]
    unknown: list[str]

    @property
    def passed(self) -> bool:
        return bool(self.cited) and not self.unknown


def check_citations(answer: str, source_citations: list[str]) -> CitationCheck:
    """A citation counts as known if its paragraph and law appear in the sources.

    Comparing on paragraph level lets "[§ 9 EStG]" pass when the source is "§ 9 Abs. 1 EStG",
    but "[§ 10 EStG]" fails because the model never saw that paragraph.
    """
    known = {paragraph_key(citation) for citation in source_citations}
    cited = [match.strip() for match in CITATION.findall(answer)]
    unknown = [citation for citation in cited if paragraph_key(citation) not in known]
    return CitationCheck(cited=cited, unknown=unknown)


def paragraph_key(citation: str) -> tuple[str, str] | None:
    """'§ 9 Abs. 1 EStG' -> ('9', 'estg'), so citations match law texts on paragraph level."""
    match = SECTION_AND_LAW.search(citation.strip())
    return (match.group(1), match.group(2).lower()) if match else None


def cites_source(citation: str, source_citation: str) -> bool:
    """Whether a citation from the answer points to this law text.

    "[§ 152 Abs. 5 AO]" points only to Absatz 5, while "[§ 152 AO]" points to every Absatz of
    § 152. Comparing paragraphs alone marked all six Absätze of § 152 as cited in the UI.
    """
    if paragraph_key(citation) != paragraph_key(source_citation):
        return False
    absatz, source_absatz = ABSATZ.search(citation), ABSATZ.search(source_citation)
    return absatz is None or source_absatz is None or absatz.group(1) == source_absatz.group(1)
