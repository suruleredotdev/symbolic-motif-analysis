"""Archive check: catalogue join, prompt, stage behaviour and corpus feed."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

from panel_art.archive import (
    ARCHIVE_CHECK_SCHEMA,
    CURATED_RECORDS,
    ArchiveIndex,
    archive_lines,
    build_archive_prompt,
    find_records_file,
    is_current,
    panel_registration,
    render_archive_markdown,
)
from panel_art.interpret import (
    InterpretationStore,
    Interpreter,
    build_corpus_prompt,
    build_panel_prompt,
    load_corpus,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

DOOR = "EBA-Div_00303_Ado_Ekiti_q166559_i1_panel_00"
DRAWING = "KBA_19157_q221668_i1_panel_00"
TRAY = "EBA-Div_00302_q166558_i1_panel_00"

# Shaped like the real export: mixed English and German field names, the
# door's plate given only on a cross-referenced card.
RECORDS = [
    {"registration_number": "EBA-Div 00303", "title": "Palace door of the Prince of Ado",
     "reference": "EBA-B 00409 EBA-B 00410"},
    {"register_nr.": "EBA-B 00409", "verweis": "EBA-Div 00303 EBA-B 00410",
     "titel": "Tür des Königs von Ado.",
     "publikation": "Frobenius, Leo 1923: Das unbekannte Afrika. München, Beck.",
     "publikationsstelle": "Taf. 183"},
    {"registration_number": "KBA 19157", "historical_image_description": "Door, mythology",
     "publication": "Frobenius, Leo 1923: The Unknown Africa. Munich, Beck.",
     "publication_office": "Plate 183."},
    {"registration_number": "EBA-Div 00302", "register_title": "Ifa oracle board"},
    {"register_nr.": "EBA-B 00713~b", "verweis": "EBA-B 00713 EBA-Div 00302",
     "deskriptive_bearbeitung": "vier Götterpaare"},
    # Two different trays on one page of a book.
    {"registration_number": "KBA 10298", "historical_image_description": "Ifabrett 29 cm",
     "publication": "Frobenius, Leo 1926: The Atlantic Gods.", "publication_office": "p. 183"},
    {"registration_number": "KBA 10305", "historical_image_description": "Ifabrett 24 cm",
     "publication": "Frobenius, Leo 1926: The Atlantic Gods.", "publication_office": "p. 183"},
]

CHECK = {
    "panel_stem": "panel_a", "confidence": "medium", "revision": "Name the pairs as gods.",
    "reading_generated_at": "t1", "records": ["X 1"],
    "links": [{"panel_stem": "panel_b", "basis": "cited to the same plate: plate 183 (1923)"}],
    "claims": [
        {"claim": "Four pairs.", "source": "X 1", "kind": "observation", "verdict": "agrees",
         "note": "I count four."},
        {"claim": "The pairs are gods.", "source": "X 1", "kind": "interpretation",
         "verdict": "conflicts", "note": "The reading says couples."},
        {"claim": "From a grave.", "source": "X 1", "kind": "provenance",
         "verdict": "not_checkable", "note": "Not visible."},
    ],
}


@pytest.fixture
def index() -> ArchiveIndex:
    return ArchiveIndex(RECORDS)


# ── The join ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("stem,expected", [
    ("KBA_19153_Yoruba_q221664_i1_panel_00", "KBA 19153"),
    ("FoA_04-5580_Modakeke_(Ife)_q48630_i3_panel_00", "FoA 04-5580"),
    ("EBA-Div_00302_q166558_i1_panel_00", "EBA-Div 00302"),
    ("EBA-B_00558~a_q98080_i1_panel_00", "EBA-B 00558~a"),
    ("EBA-A2_00309_Ife_q160898_i1_panel_00", "EBA-A2 00309"),
    ("panel_a", None),
])
def test_panel_registration(stem, expected):
    assert panel_registration(stem) == expected


def test_records_are_followed_in_both_directions(index):
    # The tray's own record cites nothing; the fuller card cites the tray.
    assert [r.registration for r in index.for_panel(TRAY)] == ["EBA-Div 00302", "EBA-B 00713~b"]
    assert [r.registration for r in index.for_panel(DOOR)] == ["EBA-Div 00303", "EBA-B 00409"]
    assert index.for_panel("panel_a") == []


def test_english_and_german_exports_of_one_record_are_merged():
    index = ArchiveIndex([
        {"registration_number": "KBA 1", "title": "Door", "reference": "KBA 2"},
        {"register_nr.": "KBA 1", "titel": "Tür", "verweis": "KBA 2"},
    ])
    record = index.records["KBA 1"]
    assert record.fields["title"] == ["Door", "Tür"]
    assert record.references == ["KBA 2"]


def test_a_shared_plate_links_the_drawing_to_the_door(index):
    links = index.panel_links(DRAWING, [DOOR, DRAWING, TRAY])
    assert [link.panel_stem for link in links] == [DOOR]
    assert "plate 183 (1923)" in links[0].basis
    assert [link.panel_stem for link in index.panel_links(DOOR, [DOOR, DRAWING])] == [DRAWING]


def test_a_shared_page_or_photograph_is_not_a_link(index):
    a, b = "KBA_10298_q1_i1_panel_00", "KBA_10305_q2_i1_panel_00"
    assert index.panel_links(a, [a, b]) == []
    assert index.panel_links(DOOR, [DOOR, DOOR.replace("panel_00", "panel_01")]) == []


def test_curated_records_cover_every_saved_reading():
    index = ArchiveIndex.load(CURATED_RECORDS)
    stems = [p.stem for p in (REPO_ROOT / "readings" / "2026-09-prompts-v2").glob("*_panel_*.json")]
    assert stems and all(index.for_panel(s) for s in stems)


def test_full_export_beside_the_analysis_is_preferred(tmp_path: Path):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    assert find_records_file(analysis) == CURATED_RECORDS
    (tmp_path / "frobenius_all.json").write_text("[]")
    assert find_records_file(analysis) == (tmp_path / "frobenius_all.json").resolve()


# ── Prompt and call ──────────────────────────────────────────────────────────

def test_prompt_holds_reading_records_and_links(index):
    prompt = build_archive_prompt(
        TRAY, {"title": "Couples", "narrative": "Marriage."}, index.for_panel(TRAY),
        index.panel_links(DRAWING, [DOOR]))
    assert "Title: Couples" in prompt and "Narrative: Marriage." in prompt
    assert "EBA-Div 00302 (this object)" in prompt
    assert "EBA-B 00713~b (cross-referenced card)" in prompt and "vier Götterpaare" in prompt
    assert f"{DOOR}: cited to the same plate" in prompt
    assert "not a translation" in prompt and "count the" in prompt


def test_panel_prompt_stays_blind_to_the_catalogue(analysis_dir: Path):
    # The check only means something while the panel pass never sees a record.
    corpus = load_corpus(analysis_dir)
    prompt = build_panel_prompt(corpus.layout_for("panel_a"), corpus.motifs_for_panel("panel_a"), [])
    assert "ARCHIVE'S RECORDS" not in prompt and "registration" not in prompt


def test_check_archive_sends_the_image_and_records_its_inputs(analysis_dir: Path, index):
    corpus = load_corpus(analysis_dir)
    sent = {}

    class Stub(Interpreter):
        def _json_call(self, content, max_tokens, schema):
            sent["content"], sent["schema"] = content, schema
            return {"claims": [], "revision": "", "confidence": "low"}

    result = Stub(client=object(), model="test-model").check_archive(
        corpus, "panel_a", {"title": "T", "generated_at": "t1"},
        index.for_panel(TRAY), index.panel_links(DRAWING, [DOOR]))
    assert sum(c["type"] == "image" for c in sent["content"]) == 1
    assert sent["schema"] is ARCHIVE_CHECK_SCHEMA
    assert result["records"] == ["EBA-Div 00302", "EBA-B 00713~b"]
    assert result["links"][0]["panel_stem"] == DOOR
    assert result["reading_generated_at"] == "t1" and result["model"] == "test-model"


# ── Storage and corpus feed ──────────────────────────────────────────────────

def test_store_round_trip_writes_markdown_conflicts_first(tmp_path: Path):
    store = InterpretationStore(tmp_path / "interpretation")
    store.save_archive_checks({"panel_a": CHECK})
    assert store.load_archive_checks() == {"panel_a": CHECK}
    md = (tmp_path / "interpretation" / "archive_checks.md").read_text()
    assert "1 agrees, 1 conflicts, 1 not checkable" in md
    assert md.index("The pairs are gods.") < md.index("Four pairs.")
    assert "nothing to check" in render_archive_markdown({"p": {"claims": []}})


def test_corpus_prompt_carries_checks_that_bear_on_a_reading():
    prompt = build_corpus_prompt({}, {"panel_a": {"title": "A"}}, {}, None, {"panel_a": CHECK})
    assert "CHECKED AGAINST THE ARCHIVE" in prompt
    assert "conflicts (interpretation, X 1): The pairs are gods." in prompt
    assert "Tied to panel_b" in prompt
    assert "From a grave." not in prompt                  # not checkable: no evidence
    assert prompt.index("CHECKED AGAINST") < prompt.index("DATA NOTE")
    assert archive_lines({"p": {"claims": [CHECK["claims"][2]]}}) == []
    assert "CHECKED AGAINST" not in build_corpus_prompt({}, {}, {}, None, None)


def test_a_check_goes_stale_when_its_reading_is_regenerated():
    assert is_current(CHECK, {"generated_at": "t1"})
    assert not is_current(CHECK, {"generated_at": "t2"})
    assert not is_current(None, {})


# ── The stage ────────────────────────────────────────────────────────────────

def _load_cli():
    spec = importlib.util.spec_from_file_location(
        "interpret_motifs_archive", REPO_ROOT / "scripts" / "interpret_motifs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cli = _load_cli()


class FakeInterpreter:
    checked: list[str] = []
    corpus_checks = None

    def __init__(self, *args, **kwargs):
        FakeInterpreter.checked, FakeInterpreter.corpus_checks = [], None

    def check_archive(self, corpus, stem, reading, records, links=(), **kwargs):
        FakeInterpreter.checked.append(stem)
        return {**CHECK, "panel_stem": stem, "links": [],
                "reading_generated_at": reading.get("generated_at")}

    def corpus_synthesis(self, briefs, readings, scale, **kwargs):
        FakeInterpreter.corpus_checks = kwargs.get("archive_checks")
        return "# Essay"


@pytest.fixture
def archive_run(analysis_dir: Path, monkeypatch):
    """The synthetic corpus renamed to catalogued stems, with the door read."""
    for old, new in (("panel_a", DOOR), ("panel_b", TRAY)):
        shutil.move(analysis_dir / "panels" / f"{old}.png", analysis_dir / "panels" / f"{new}.png")
        for kind in ("detections", "approved"):
            shutil.move(analysis_dir / "annotated" / f"{old}_{kind}.json",
                        analysis_dir / "annotated" / f"{new}_{kind}.json")
    (analysis_dir.parent / "frobenius_all.json").write_text(json.dumps(RECORDS))
    store = InterpretationStore(analysis_dir / "interpretation")
    store.save_panel(DOOR, {"title": "Door", "generated_at": "t1"})
    monkeypatch.setattr(cli, "Interpreter", FakeInterpreter)

    def run(*extra: str) -> int:
        return cli.main(["--analysis-dir", str(analysis_dir), *extra])

    return run, store


def test_stage_checks_read_panels_and_names_unread_ones(archive_run, capsys):
    run, store = archive_run
    assert run("--stage", "archive") == 0
    out = capsys.readouterr().out
    assert FakeInterpreter.checked == [DOOR]
    assert "Planned API calls: 1 " in out
    assert f"{TRAY}: Ifa oracle board" in out              # a record but no reading
    assert set(store.load_archive_checks()) == {DOOR}


def test_stage_resume_rechecks_only_a_changed_reading(archive_run):
    run, store = archive_run
    run("--stage", "archive")
    run("--stage", "archive", "--resume")
    assert FakeInterpreter.checked == []

    store.save_panel(DOOR, {"title": "Door, reread", "generated_at": "t2"})
    run("--stage", "archive", "--resume")
    assert FakeInterpreter.checked == [DOOR]


def test_limiting_the_stage_keeps_other_panels_checks(archive_run):
    run, store = archive_run
    store.save_archive_checks({TRAY: CHECK})
    run("--stage", "archive", "--panels", DOOR)
    assert set(store.load_archive_checks()) == {DOOR, TRAY}


def test_stage_dry_run_prints_the_prompt_and_writes_nothing(archive_run, capsys):
    run, store = archive_run
    assert run("--stage", "archive", "--dry-run") == 0
    assert "THE ARCHIVE'S RECORDS" in capsys.readouterr().out
    assert not store.archive_checks_path.exists()


def test_corpus_stage_leaves_out_stale_checks(archive_run, capsys):
    run, store = archive_run
    run("--stage", "archive")
    run("--stage", "corpus")
    assert set(FakeInterpreter.corpus_checks) == {DOOR}

    store.save_panel(DOOR, {"title": "Door, reread", "generated_at": "t2"})
    run("--stage", "corpus")
    assert FakeInterpreter.corpus_checks == {}
    assert "1 archive check(s) predate" in capsys.readouterr().out


def test_missing_records_file_is_an_error(archive_run, tmp_path: Path):
    run, _ = archive_run
    assert run("--stage", "archive", "--archive-records", str(tmp_path / "nope.json")) == 1
