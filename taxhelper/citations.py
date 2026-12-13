"""Finds the [§ ...] citations in an answer and checks them against the retrieved law texts."""

import re
from dataclasses import dataclass

CITATION = re.compile(r"\[(§[^\]]+)\]")
SECTION_AND_LAW = re.compile(r"§\s*(\d+[a-z]?).*?([A-ZÄÖÜ][A-Za-zÄÖÜäöü]+)\s*$")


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
