"""Downloads the official law XML from gesetze-im-internet.de and splits it into citable chunks."""

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

DOWNLOAD_URL = "https://www.gesetze-im-internet.de/{law_id}/xml.zip"
PARAGRAPH_URL = "https://www.gesetze-im-internet.de/{law_id}/__{number}.html"
# A whole paragraph is one chunk while it is short. Longer ones are split by Absatz,
# and very long Absätze into parts, so the LLM context stays small.
MAX_PARAGRAPH_CHARS = 1500
MAX_CHUNK_CHARS = 2000
# An Absatz starts with its number in brackets, for example "(3) Die Frist ...".
ABSATZ_START = re.compile(r"^\((\d+[a-z]?)\)\s*")
YEAR_SUFFIX = re.compile(r"\s+\d{4}$")


@dataclass(frozen=True)
class LawChunk:
    chunk_id: str
    law: str
    section: str
    absatz: str | None
    title: str
    text: str

    @property
    def citation(self) -> str:
        absatz = f" Abs. {self.absatz}" if self.absatz else ""
        return f"{self.section}{absatz} {self.law}"


def download_law(law_id: str, laws_dir: Path) -> Path:
    """Saves the law XML once and reuses it on later runs."""
    target = laws_dir / f"{law_id}.xml"
    if target.exists():
        return target
    response = requests.get(DOWNLOAD_URL.format(law_id=law_id), timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        xml_name = next(name for name in archive.namelist() if name.endswith(".xml"))
        laws_dir.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(xml_name))
    return target


def parse_law(xml_path: Path) -> list[LawChunk]:
    root = ET.parse(xml_path).getroot()
    law = _law_abbreviation(root)
    chunks = []
    for norm in root.iter("norm"):
        section = (norm.findtext("metadaten/enbez") or "").strip()
        content = norm.find("textdaten/text/Content")
        if not section.startswith("§") or content is None:
            continue
        title = (norm.findtext("metadaten/titel") or "").strip()
        absaetze = [_element_text(p) for p in content.findall("P")]
        absaetze = [text for text in absaetze if text]
        if not absaetze or _is_repealed(absaetze):
            continue
        chunks.extend(_chunk_paragraph(law, section, title, absaetze))
    return chunks


def _law_abbreviation(root: ET.Element) -> str:
    """The official short name ("AO") is only in the first norm; the others carry "AO 1977".

    A few laws keep the year in the short name ("KraftStG 2002"). People cite them without it,
    and the citation check reads the law as the last word, so the year is dropped.
    """
    header = root.find("norm/metadaten")
    name = (header.findtext("amtabk") or header.findtext("jurabk")).strip()
    return YEAR_SUFFIX.sub("", name)


def law_ids_by_name(laws_dir: Path, law_ids: tuple[str, ...]) -> dict[str, str]:
    """Maps the short name in the chunks ("AO") to the folder name on the website ("ao_1977")."""
    return {_law_abbreviation(ET.parse(laws_dir / f"{law_id}.xml").getroot()): law_id for law_id in law_ids}


def paragraph_url(chunk: LawChunk, law_id: str) -> str:
    """The paragraph on gesetze-im-internet.de, where the user can read the official text."""
    return PARAGRAPH_URL.format(law_id=law_id, number=chunk.section.removeprefix("§").strip())


def save_chunks(chunks: list[LawChunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[LawChunk]:
    with path.open(encoding="utf-8") as file:
        return [LawChunk(**json.loads(line)) for line in file]


def _chunk_paragraph(law: str, section: str, title: str, absaetze: list[str]) -> list[LawChunk]:
    # "AO" + "§ 152" -> "ao-p152": an id without spaces or special characters.
    base_id = f"{law}-{section}".replace(" ", "").replace("§", "p").lower()
    full_text = "\n".join(absaetze)
    if len(full_text) <= MAX_PARAGRAPH_CHARS:
        return [LawChunk(base_id, law, section, None, title, full_text)]

    chunks = []
    for index, text in enumerate(absaetze):
        match = ABSATZ_START.match(text)
        absatz = match.group(1) if match else None
        for part, part_text in enumerate(_split_long_text(text)):
            # Some Absätze have no number; then their position keeps the id unique.
            chunk_id = f"{base_id}-{absatz or index}-{part}"
            chunks.append(LawChunk(chunk_id, law, section, absatz, title, part_text))
    return chunks


def _split_long_text(text: str) -> list[str]:
    """Cuts at sentence ends so that each part stays under MAX_CHUNK_CHARS."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    parts, current = [], ""
    # ";" counts as a sentence end too, because long legal lists end each point with ";".
    for sentence in re.split(r"(?<=[.;])\s+", text):
        if current and len(current) + len(sentence) > MAX_CHUNK_CHARS:
            parts.append(current.strip())
            current = ""
        current += sentence + " "
    if current.strip():
        parts.append(current.strip())
    return parts


def _element_text(element: ET.Element) -> str:
    """Plain text of an XML element without the small sentence numbers (SUP class="Rec")."""
    pieces = []

    def walk(node: ET.Element) -> None:
        skip = node.tag == "SUP" and node.get("class") == "Rec"
        if node.text and not skip:
            pieces.append(node.text)
        # List and table cells have no space between them in the XML, so words would stick together.
        if node.tag in ("DT", "DD", "LA", "Row"):
            pieces.append(" ")
        for child in node:
            walk(child)
            if child.tail:
                pieces.append(child.tail)

    walk(element)
    return re.sub(r"\s+", " ", "".join(pieces)).strip()


def _is_repealed(absaetze: list[str]) -> bool:
    return len(absaetze) == 1 and absaetze[0].strip("() -").lower() == "weggefallen"
