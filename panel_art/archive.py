"""
Archive check — hold each finished reading against the archive's own record.

The panel pass reads an object from its image. The Frobenius catalogue often
says something about the same object: what a tray depicts, which plate it was
published on, which other card or negative records it. That text is the nearest
thing this collection has to a parallel text, so it is most useful as a test:
the panel pass never sees it, and this pass reveals it afterwards and asks
where the two agree, where they conflict and what the record adds.

A record is not a translation. It is what a collector or cataloguer wrote, so
a conflict is a question to settle, not proof that the reading is wrong.

Two halves, as elsewhere in the pipeline:

  ArchiveIndex            deterministic, no API. Joins panels to catalogue
                          records by registration number, follows the records'
                          cross-references, and links panels that the archive
                          ties together (a cross-reference, or one plate).
  build_archive_prompt    the text half of the call; Interpreter.check_archive
                          attaches the annotated panel.

Output lives in interpretation/archive_checks.json (+ archive_checks.md) and
feeds the corpus synthesis.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
CURATED_RECORDS = REPO_ROOT / "panel_art_dataset" / "frobenius_panel_art.json"

VERDICTS = ["agrees", "conflicts", "adds", "not_checkable"]
CLAIM_KINDS = ["observation", "interpretation", "provenance"]

ARCHIVE_CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "description": "One entry per distinct thing the archive says about this object.",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string",
                              "description": "What the record says, in English, in one sentence."},
                    "source": {"type": "string",
                               "description": "Registration number of the record that says it."},
                    "kind": {"type": "string", "enum": CLAIM_KINDS,
                             "description": "observation: visible on the object. interpretation: "
                                            "what someone says it means. provenance: place, date, "
                                            "publication, or which records show one object."},
                    "verdict": {"type": "string", "enum": VERDICTS,
                                "description": "agrees / conflicts: against the reading. adds: the "
                                               "reading is silent on it. not_checkable: neither the "
                                               "image nor the reading can bear on it."},
                    "note": {"type": "string",
                             "description": "Why, in one sentence. For a number, give the count "
                                            "you make on the image."},
                },
                "required": ["claim", "source", "kind", "verdict", "note"],
                "additionalProperties": False,
            },
        },
        "revision": {"type": "string",
                     "description": "What the reading should now say differently, in one to three "
                                    "sentences. Empty if nothing changes."},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["claims", "revision", "confidence"],
    "additionalProperties": False,
}


# ── Records ──────────────────────────────────────────────────────────────────

# The export mixes English and German field names, depending on the page
# language when each result was scraped. (label, source fields)
_FIELDS: list[tuple[str, tuple[str, ...]]] = [
    ("title", ("title", "titel")),
    ("register title", ("register_title", "registertitel")),
    ("description", ("descriptive_editing", "deskriptive_bearbeitung",
                     "historical_image_description", "histor._bildbeschreibung")),
    ("keywords", ("historical_keywords", "histor._stichworte", "keywords", "schlagworte")),
    ("place", ("location", "ort", "historical_location", "histor._lokalisierung")),
    ("date", ("date_of_origin", "entstehungsdatum")),
    ("size (cm)", ("dimensions_(w_x_h_x_d_x_ø_in_cm)",)),
    ("published in", ("publication", "publikation")),
    ("plate or page", ("publication_office", "publikationsstelle")),
    ("remarks", ("remarks", "bemerkungen", "original_source_reference",
                 "ursprüngl._herkunftsverweis")),
]
_REFERENCE_FIELDS = ("reference", "verweis")

_REG_RE = re.compile(r"[A-Z][A-Za-z]*(?:-[A-Z][A-Za-z0-9]*)? \d[\d-]*(?:~[A-Za-z0-9]+)?")
_STEM_REG_RE = re.compile(r"^([A-Z][A-Za-z]*(?:-[A-Z][A-Za-z0-9]*)?)_(\d[\d-]*(?:~[A-Za-z0-9]+)?)(?=_|$)")
_YEAR_RE = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
_PLATE_RE = re.compile(r"\b(?:Taf(?:el|\.)?|Plate|Pl\.)\s*(\d+)", re.IGNORECASE)


@dataclass
class ArchiveRecord:
    """One catalogue entry, with the English and German exports of it merged."""

    registration: str
    fields: dict[str, list[str]] = field(default_factory=dict)
    references: list[str] = field(default_factory=list)
    plates: set[tuple[str, str]] = field(default_factory=set)      # (year, plate number)

    def merge(self, raw: dict) -> None:
        for label, names in _FIELDS:
            for name in names:
                value = re.sub(r"\s+", " ", str(raw.get(name) or "")).strip()
                if value and value not in self.fields.setdefault(label, []):
                    self.fields[label].append(value)
        for name in _REFERENCE_FIELDS:
            for reg in _REG_RE.findall(str(raw.get(name) or "")):
                if reg != self.registration and reg not in self.references:
                    self.references.append(reg)
        # Only plates identify an object well enough to link two records: a
        # page of a book often shows several unrelated trays.
        year = _YEAR_RE.search(str(raw.get("publication") or raw.get("publikation") or ""))
        plate = _PLATE_RE.search(
            str(raw.get("publication_office") or raw.get("publikationsstelle") or ""))
        if year and plate:
            self.plates.add((year.group(1), plate.group(1)))

    @property
    def says_something(self) -> bool:
        return any(self.fields.get(k) for k in ("title", "register title", "description",
                                                "keywords"))

    @property
    def headline(self) -> str:
        for key in ("title", "description", "register title", "keywords"):
            if self.fields.get(key):
                return self.fields[key][0]
        return ""

    def lines(self) -> list[str]:
        return [f"{label}: {' / '.join(values)}"
                for label, _ in _FIELDS if (values := self.fields.get(label))]


@dataclass
class PanelLink:
    """Another panel the archive ties to this one, and on what basis."""

    panel_stem: str
    basis: str


def panel_registration(stem: str) -> str | None:
    """"FoA 04-5578" for "FoA_04-5578_Modakeke_(Ife)_q48628_i1_panel_00"."""
    m = _STEM_REG_RE.match(stem)
    return f"{m.group(1)} {m.group(2)}" if m else None


class ArchiveIndex:
    """Catalogue records by registration number, with their cross-references."""

    def __init__(self, raw_records: Iterable[dict] = ()) -> None:
        self.records: dict[str, ArchiveRecord] = {}
        self._cited_by: dict[str, list[str]] = {}
        for raw in raw_records:
            reg = str(raw.get("registration_number") or raw.get("register_nr.") or "").strip()
            if reg:
                self.records.setdefault(reg, ArchiveRecord(reg)).merge(raw)
        for reg, record in self.records.items():
            for ref in record.references:
                self._cited_by.setdefault(ref, []).append(reg)

    @classmethod
    def load(cls, path: Path) -> "ArchiveIndex":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["records"] if isinstance(data, dict) else data)

    def for_panel(self, stem: str) -> list[ArchiveRecord]:
        """The panel's own record first, then records one cross-reference away.

        References are followed in both directions, because the fuller
        description is often on the other card and only one side cites.
        """
        reg = panel_registration(stem)
        if reg is None:
            return []
        own = self.records.get(reg)
        linked = [*(own.references if own else []), *self._cited_by.get(reg, [])]
        regs = dict.fromkeys([reg, *linked])
        return [self.records[r] for r in regs if r in self.records]

    def panel_links(self, stem: str, stems: Sequence[str]) -> list[PanelLink]:
        """Other panels the archive ties to `stem`: cross-referenced, or on one plate.

        A plate can show several objects, so a shared plate is a lead to check
        against the images, not an identification.
        """
        own_reg = panel_registration(stem)
        mine = self.for_panel(stem)
        if own_reg is None or not mine:
            return []
        my_regs = {r.registration for r in mine}
        my_plates = set().union(*(r.plates for r in mine))

        links = []
        for other in stems:
            reg = panel_registration(other)
            if reg is None or reg == own_reg:             # crops of one photograph
                continue
            theirs = self.for_panel(other)
            shared = my_regs & {r.registration for r in theirs}
            plates = my_plates & set().union(*(r.plates for r in theirs))
            if shared:
                links.append(PanelLink(other, "cross-referenced in the catalogue via "
                                              + ", ".join(sorted(shared))))
            elif plates:
                links.append(PanelLink(other, "cited to the same plate: " + ", ".join(
                    f"plate {n} ({year})" for year, n in sorted(plates))))
        return links


def find_records_file(analysis_dir: Path) -> Path:
    """The full catalogue export beside the analysis if present, else the curated file.

    The full export carries more of the cross-referenced cards, so it finds
    links the 108-record curated file cannot.
    """
    full = Path(analysis_dir).resolve().parent / "frobenius_all.json"
    return full if full.exists() else CURATED_RECORDS


# ── Prompt ───────────────────────────────────────────────────────────────────

def build_archive_prompt(stem: str, reading: dict, records: Sequence[ArchiveRecord],
                         links: Sequence[PanelLink] = ()) -> str:
    """Text half of an archive check (the annotated panel image is attached)."""
    own_reg = panel_registration(stem)
    lines = [
        f"This object, {stem}, was read from its image, without the archive's record of "
        "it. Now compare that reading with what the archive says.",
        "",
        "THE READING:",
        f"  Title: {reading.get('title', '')}",
    ]
    for label, key in (("Object", "object_type"), ("Summary", "summary"),
                       ("Composition", "composition"), ("Narrative", "narrative"),
                       ("Hypotheses", "hypotheses")):
        if reading.get(key):
            lines.append(f"  {label}: {reading[key]}")
    for reg in reading.get("register_readings") or []:
        lines.append(f"  Register {reg.get('register')}: {reg.get('reading', '')}")

    lines += ["", "THE ARCHIVE'S RECORDS (some in German):"]
    for record in records:
        relation = "this object" if record.registration == own_reg else "cross-referenced card"
        lines.append(f"  {record.registration} ({relation})")
        lines.extend(f"    {line}" for line in record.lines())

    if links:
        lines += ["", "OTHER PANELS THE ARCHIVE TIES TO THIS ONE (leads, not identifications):"]
        lines.extend(f"  {link.panel_stem}: {link.basis}" for link in links)

    lines += [
        "",
        "Take the records' statements one at a time and say whether each agrees with "
        "the reading, conflicts with it, adds something it missed, or cannot be checked. "
        "Look at the image before deciding: where a record gives a number, count the "
        "carved elements yourself and report your count even if it differs. Keep what "
        "the record observes apart from what it interprets. These are the words of a "
        "collector or cataloguer, often from 1910-1923, not a translation of the "
        "carving: a conflict does not make the reading wrong, and an agreement on "
        "meaning is weaker than an agreement on what is visible. The record describes "
        "the whole photograph or card, of which this panel may be one crop. A cross-referenced "
        "card may show a different object, so say so if its description does not fit. "
        "Skip catalogue boilerplate. If the record says nothing about this object "
        "beyond its type, return no claims. Keep every field short.",
    ]
    return "\n".join(lines)


# ── Rendering and corpus feed ────────────────────────────────────────────────

def verdict_counts(check: dict) -> dict[str, int]:
    counts = dict.fromkeys(VERDICTS, 0)
    for claim in check.get("claims") or []:
        if claim.get("verdict") in counts:
            counts[claim["verdict"]] += 1
    return counts


def is_current(check: dict | None, reading: dict) -> bool:
    """False once the reading a check was made against has been regenerated."""
    return bool(check) and check.get("reading_generated_at") == reading.get("generated_at")


def _claims_in_order(check: dict) -> list[dict]:
    order = {"conflicts": 0, "adds": 1, "agrees": 2, "not_checkable": 3}
    return sorted(check.get("claims") or [], key=lambda c: order.get(c.get("verdict"), 9))


def archive_lines(checks: dict[str, dict]) -> list[str]:
    """The checks that bear on a reading, for the corpus prompt."""
    lines: list[str] = []
    for stem in sorted(checks):
        check = checks[stem]
        claims = [c for c in _claims_in_order(check) if c.get("verdict") != "not_checkable"]
        links = check.get("links") or []
        if not claims and not links:
            continue
        lines.append(f"— {stem} [confidence: {check.get('confidence', '?')}]")
        for c in claims:
            lines.append(f"  {c['verdict']} ({c.get('kind', '?')}, {c.get('source', '?')}): "
                         f"{c.get('claim', '')} {c.get('note', '')}".rstrip())
        if check.get("revision"):
            lines.append(f"  Revision: {check['revision']}")
        lines.extend(f"  Tied to {link['panel_stem']}: {link['basis']}" for link in links)
    return lines


def render_archive_markdown(checks: dict[str, dict]) -> str:
    lines = ["# Readings checked against the archive", "",
             "Each reading was made from the image alone; the archive's record was shown "
             "afterwards. Records are a collector's or cataloguer's words, not translations.",
             ""]
    for stem in sorted(checks):
        check = checks[stem]
        counts = verdict_counts(check)
        tally = ", ".join(f"{n} {v.replace('_', ' ')}" for v, n in counts.items() if n)
        lines += [f"## {stem}", "",
                  f"**{tally or 'nothing to check'}** — confidence: {check.get('confidence', '?')}",
                  ""]
        for c in _claims_in_order(check):
            lines.append(f"- **{c.get('verdict', '?').replace('_', ' ')}** "
                         f"({c.get('kind', '?')}, {c.get('source', '?')}): "
                         f"{c.get('claim', '')} {c.get('note', '')}".rstrip())
        if check.get("revision"):
            lines += ["", f"*Revision:* {check['revision']}"]
        for link in check.get("links") or []:
            lines += ["", f"*Tied to {link['panel_stem']}:* {link['basis']}"]
        lines.append("")
    return "\n".join(lines)
