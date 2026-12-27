#!/usr/bin/env python3
"""
interpret_motifs.py — Phase 6 driver: turn the cluster analysis into an interpretation.

Runs the passes in `panel_art/interpret.py` over an analysis directory
produced by the pipeline, and writes the results to `<analysis>/interpretation/`.

Usage:
  # ONE call joining everything already on disk — the default, start here
  python3 scripts/interpret_motifs.py \\
      --analysis-dir frobenius_artifacts/analysis \\
      --embeddings motif_embeddings_edges.npy \\
      --paths      motif_paths_edges.txt

  # The staged flow: adds a call per cluster, per panel and per likely pair of
  # panels so the model sees the actual images. Much slower and costlier — use
  # it once the direct synthesis shows the analysis is worth the depth.
  python3 scripts/interpret_motifs.py \\
      --analysis-dir frobenius_artifacts/analysis \\
      --embeddings motif_embeddings_edges.npy \\
      --paths      motif_paths_edges.txt \\
      --stage all --resume

  # Inspect what would be sent — no API key needed, no calls made
  python3 scripts/interpret_motifs.py --analysis-dir ... --stage all --dry-run

  # Just the cross-panel comparisons: list the pairs first, then run them
  python3 scripts/interpret_motifs.py --analysis-dir ... --stage compare --dry-run
  python3 scripts/interpret_motifs.py --analysis-dir ... --stage compare --resume

  # Test finished panel readings against the archive's own records
  python3 scripts/interpret_motifs.py --analysis-dir ... --stage archive --dry-run
  python3 scripts/interpret_motifs.py --analysis-dir ... --stage archive --resume

  # Just the cluster briefs, or just one panel
  python3 scripts/interpret_motifs.py --analysis-dir ... --stage clusters
  python3 scripts/interpret_motifs.py --analysis-dir ... --stage panels \\
      --panels EBA-Div_00311_Ife_q166566_i1_panel_00

Stages depend on one another: `panels` reads `clusters.json` if it exists (and
warns if it does not, since the readings are much thinner without it);
`compare` picks likely pairs of panels (shared families, embeddings, labels
and panel readings) and shows the model both at once, to catch a drawing and a
photograph of one object, copies, and shared workshops; `archive` reveals the
catalogue's record of each panel, which the panel pass never sees, and tests the
reading against it; `corpus` reads all of them. `--stage all` runs
clusters → panels → compare → archive → corpus.

Environment:
  ANTHROPIC_API_KEY  — required unless --dry-run

Dependencies:
  pip install anthropic pillow numpy
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow running as `python3 scripts/interpret_motifs.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from panel_art.interpret import (  # noqa: E402
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    Corpus,
    InterpretationStore,
    Interpreter,
    build_cluster_prompt,
    build_corpus_prompt,
    build_direct_prompt,
    build_panel_prompt,
    cluster_context_lines,
    compute_cluster_stats,
    corpus_scale,
    load_corpus,
    stale_briefs,
    render_clusters_markdown,
)
from panel_art.archive import (  # noqa: E402
    ArchiveIndex,
    build_archive_prompt,
    find_records_file,
    is_current,
    verdict_counts,
)
from panel_art.compare import build_comparison_prompt, select_pairs  # noqa: E402
from panel_art.layout import render_layout_text  # noqa: E402


# ── Stages ───────────────────────────────────────────────────────────────────

ALL_STAGES = ["clusters", "panels", "compare", "archive", "corpus"]

def run_clusters(
    corpus: Corpus,
    stats: dict,
    store: InterpretationStore,
    interpreter: Interpreter | None,
    resume: bool,
    dry_run: bool,
    delay: float,
    exemplars: int,
) -> dict[str, dict]:
    briefs = store.load_clusters() if resume else {}
    todo = [cid for cid in sorted(stats) if str(cid) not in briefs]

    print(f"\n{'═' * 68}")
    print(f"Stage 1 — cluster briefs: {len(todo)} to generate "
          f"({len(briefs)} already on disk)")

    for n, cid in enumerate(todo, start=1):
        st = stats[cid]
        print(f"\n  [{n}/{len(todo)}] cluster {cid} — {st.size} motifs, "
              f"{st.panel_spread} panel(s)"
              + (f", cohesion {st.cohesion:.3f}" if st.cohesion is not None else ""))

        if dry_run:
            members = corpus.clusters().get(cid, [])
            print(_boxed(build_cluster_prompt(st, members, len(st.exemplar_keys))))
            continue

        assert interpreter is not None
        started = time.monotonic()
        try:
            brief = interpreter.cluster_brief(corpus, st, max_dim=512)
        except Exception as exc:                       # keep going; one bad cluster
            print(f"    FAILED after {time.monotonic() - started:.0f}s: {exc}")
            continue                                   # shouldn't sink the run

        briefs[str(cid)] = brief
        store.save_clusters(briefs)                    # checkpoint after each call
        print(f"    → {brief.get('name', '?')} [{brief.get('confidence', '?')}] "
              f"({time.monotonic() - started:.0f}s)")
        if delay and n < len(todo):
            time.sleep(delay)

    if not dry_run and briefs:
        store.save_clusters(briefs)
        (store.out_dir / "clusters.md").write_text(
            render_clusters_markdown(briefs), encoding="utf-8")
        print(f"\n  Wrote {store.clusters_path} (+ clusters.md)")

    return briefs


def run_panels(
    corpus: Corpus,
    stats: dict,
    store: InterpretationStore,
    interpreter: Interpreter | None,
    briefs: dict[str, dict],
    only: list[str] | None,
    resume: bool,
    dry_run: bool,
    delay: float,
) -> dict[str, dict]:
    readings = store.load_panels() if resume else {}
    stems = only or corpus.panel_stems()
    stems = [s for s in stems if corpus.motifs_for_panel(s)]
    todo = [s for s in stems if not (resume and s in readings)]

    print(f"\n{'═' * 68}")
    print(f"Stage 2 — panel readings: {len(todo)} to generate "
          f"({len(readings)} already on disk)")
    if not briefs:
        print("  NOTE: no cluster briefs available — readings will name families by id only."
              + (" (Expected in a dry run: stage 1 generates nothing to feed forward.)"
                 if dry_run else " Run --stage clusters first for corpus-aware readings."))

    for n, stem in enumerate(todo, start=1):
        motifs = corpus.motifs_for_panel(stem)
        layout = corpus.layout_for(stem)
        store.save_layout(stem, layout)                # deterministic, always useful

        print(f"\n  [{n}/{len(todo)}] {stem} — {len(motifs)} motifs, "
              f"{len(layout.registers)} register(s)")

        if dry_run:
            context = cluster_context_lines(motifs, briefs, stats)
            print(_boxed(build_panel_prompt(layout, motifs, context)))
            continue

        assert interpreter is not None
        started = time.monotonic()
        try:
            reading = interpreter.panel_reading(corpus, stem, briefs, stats)
        except Exception as exc:
            print(f"    FAILED after {time.monotonic() - started:.0f}s: {exc}")
            continue

        readings[stem] = reading
        store.save_panel(stem, reading)
        print(f"    → {reading.get('title', '?')} [{reading.get('confidence', '?')}] "
              f"({time.monotonic() - started:.0f}s)")
        if delay and n < len(todo):
            time.sleep(delay)

    return readings


def run_compare(
    corpus: Corpus,
    store: InterpretationStore,
    interpreter: Interpreter | None,
    readings: dict[str, dict],
    only: list[str] | None,
    resume: bool,
    dry_run: bool,
    delay: float,
    per_panel: int,
    max_pairs: int,
    min_score: float,
) -> dict[str, dict]:
    comparisons = store.load_comparisons() if resume else {}
    pairs = select_pairs(corpus, readings, per_panel=per_panel, max_pairs=max_pairs,
                         min_score=min_score, only=only)
    todo = [p for p in pairs if p.key not in comparisons]

    print(f"\n{'═' * 68}")
    print(f"Stage 2b — cross-panel comparisons: {len(todo)} pairs to compare "
          f"({len(comparisons)} already on disk)")
    if not readings:
        print("  NOTE: no panel readings yet — pairs are picked on motif families and "
              "labels alone. Run --stage panels first for better pairs.")

    for n, pair in enumerate(todo, start=1):
        print(f"\n  [{n}/{len(todo)}] {pair.a}  ↔  {pair.b}  (score {pair.score:.2f})")
        if pair.reasons:
            print(f"    why: {'; '.join(pair.reasons)}")

        if dry_run:
            print(_boxed(build_comparison_prompt(
                pair.a, pair.b, corpus.motifs_for_panel(pair.a), corpus.motifs_for_panel(pair.b),
                readings.get(pair.a), readings.get(pair.b), pair.reasons)))
            continue

        assert interpreter is not None
        started = time.monotonic()
        try:
            result = interpreter.compare_panels(corpus, pair.a, pair.b, readings, pair.reasons)
        except Exception as exc:
            print(f"    FAILED after {time.monotonic() - started:.0f}s: {exc}")
            continue

        result["score"] = round(pair.score, 4)
        comparisons[pair.key] = result
        store.save_comparisons(comparisons)            # checkpoint after each call
        print(f"    → {result.get('relation', '?')} [{result.get('confidence', '?')}] "
              f"({time.monotonic() - started:.0f}s)")
        if delay and n < len(todo):
            time.sleep(delay)

    return comparisons


def run_archive(
    corpus: Corpus,
    store: InterpretationStore,
    interpreter: Interpreter | None,
    readings: dict[str, dict],
    index: ArchiveIndex,
    only: list[str] | None,
    resume: bool,
    dry_run: bool,
    delay: float,
) -> dict[str, dict]:
    # Checks for panels outside --panels are kept: this file holds all of them.
    checks = store.load_archive_checks() if resume or only else {}
    stems = [s for s in (only or corpus.panel_stems())
             if any(r.says_something for r in index.for_panel(s))]
    readable = [s for s in stems if s in readings]
    todo = [s for s in readable if not (resume and is_current(checks.get(s), readings[s]))]

    print(f"\n{'═' * 68}")
    print(f"Stage 2c — archive checks: {len(todo)} readings to test against the catalogue "
          f"({len(readable) - len(todo)} already on disk)")

    # A panel nobody has read can still have a caption worth reading it for.
    unread = [s for s in stems if s not in readings]
    if unread:
        print(f"  {len(unread)} panel(s) have an archive record but no reading to test:")
        for stem in unread:
            print(f"    {stem}: {index.for_panel(stem)[0].headline or '(see linked records)'}")

    for n, stem in enumerate(todo, start=1):
        records = index.for_panel(stem)
        links = index.panel_links(stem, corpus.panel_stems())
        print(f"\n  [{n}/{len(todo)}] {stem} — {len(records)} record(s)")
        for link in links:
            print(f"    tied to {link.panel_stem}: {link.basis}")

        if dry_run:
            print(_boxed(build_archive_prompt(stem, readings[stem], records, links)))
            continue

        assert interpreter is not None
        started = time.monotonic()
        try:
            check = interpreter.check_archive(corpus, stem, readings[stem], records, links)
        except Exception as exc:
            print(f"    FAILED after {time.monotonic() - started:.0f}s: {exc}")
            continue

        checks[stem] = check
        store.save_archive_checks(checks)              # checkpoint after each call
        tally = ", ".join(f"{c} {v}" for v, c in verdict_counts(check).items() if c)
        print(f"    → {tally or 'nothing to check'} ({time.monotonic() - started:.0f}s)")
        if delay and n < len(todo):
            time.sleep(delay)

    return checks


def run_corpus(
    corpus: Corpus,
    store: InterpretationStore,
    interpreter: Interpreter | None,
    briefs: dict[str, dict],
    readings: dict[str, dict],
    dry_run: bool,
    comparisons: dict[str, dict] | None = None,
    archive_checks: dict[str, dict] | None = None,
) -> str | None:
    scale = corpus_scale(corpus)

    print(f"\n{'═' * 68}")
    print(f"Stage 3 — corpus synthesis: {len(briefs)} families, "
          f"{len(readings)} panel readings, {len(comparisons or {})} comparisons, "
          f"{len(archive_checks or {})} archive checks")

    if not briefs and not readings:
        print("  Nothing to synthesise — run the clusters and panels stages first.")
        return None

    if dry_run:
        print(_boxed(build_corpus_prompt(briefs, readings, scale, comparisons,
                                         archive_checks)))
        return None

    assert interpreter is not None
    markdown = interpreter.corpus_synthesis(briefs, readings, scale,
                                            comparisons=comparisons,
                                            archive_checks=archive_checks)
    path = store.save_corpus(markdown)
    print(f"\n  Wrote {path} ({len(markdown):,} characters)")
    return markdown


def run_direct(
    corpus: Corpus,
    stats: dict,
    store: InterpretationStore,
    interpreter: Interpreter | None,
    dry_run: bool,
) -> str | None:
    """One call: join the analysis already on disk and ask for the interpretation."""
    prompt = build_direct_prompt(corpus, stats)

    print(f"\n{'═' * 68}")
    print("Direct synthesis — one call over the whole corpus")
    print(f"  Prompt: {len(prompt):,} characters (~{len(prompt) // 4:,} tokens)")

    if dry_run:
        print(_boxed(prompt))
        return None

    assert interpreter is not None
    markdown = interpreter.direct_synthesis(corpus, stats)
    path = store.save_corpus(markdown)
    print(f"\n  Wrote {path} ({len(markdown):,} characters)")
    return markdown


def _planned_calls(args, stats: dict, corpus: Corpus, store: InterpretationStore,
                   index: ArchiveIndex) -> int:
    """How many API calls this invocation will make, accounting for --resume."""
    if args.stage == "direct":
        return 1

    stages = ALL_STAGES if args.stage == "all" else [args.stage]
    done_clusters = store.load_clusters() if args.resume else {}
    done_panels = store.load_panels() if args.resume else {}

    total = 0
    if "clusters" in stages:
        total += sum(1 for cid in stats if str(cid) not in done_clusters)
    if "panels" in stages:
        stems = args.panels or corpus.panel_stems()
        total += sum(1 for s in stems
                     if corpus.motifs_for_panel(s) and s not in done_panels)
    if "compare" in stages:
        done = store.load_comparisons() if args.resume else {}
        # Pairs are picked after the panels stage, so this is an upper bound.
        total += max(0, args.max_pairs - len(done))
    if "archive" in stages:
        # Readings the panels stage is about to make count too, so this is an
        # upper bound: it assumes every one of them succeeds.
        on_disk = store.load_panels()
        done = store.load_archive_checks() if args.resume else {}
        for s in args.panels or corpus.panel_stems():
            if not any(r.says_something for r in index.for_panel(s)):
                continue
            if "panels" in stages and corpus.motifs_for_panel(s) and s not in done_panels:
                total += 1
            elif s in on_disk and not is_current(done.get(s), on_disk[s]):
                total += 1
    if "corpus" in stages:
        total += 1
    return total


def _boxed(text: str, width: int = 68) -> str:
    rule = "─" * width
    return f"    ┌{rule}\n" + "\n".join(f"    │ {line}" for line in text.splitlines()) + f"\n    └{rule}"


# ── CLI ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate cluster, panel, and corpus interpretations from pipeline output",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--analysis-dir", type=Path, default=Path("frobenius_artifacts/analysis"),
                   help="Directory containing panels/, annotated/, motif_labels.json")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output directory (default: <analysis-dir>/interpretation)")
    p.add_argument("--embeddings", type=Path, default=None,
                   help="motif_embeddings_*.npy — enables cohesion, centroid exemplars, "
                        "and cluster adjacency")
    p.add_argument("--paths", type=Path, default=None,
                   help="motif_paths_*.txt matching --embeddings")
    p.add_argument("--clusters", type=Path, default=None,
                   help="Optional JSON overriding cluster assignments "
                        "(motif key or crop path → cluster id)")

    p.add_argument("--archive-records", type=Path, default=None,
                   help="Archive stage: catalogue records JSON (default: frobenius_all.json "
                        "beside the analysis directory if present, else "
                        "panel_art_dataset/frobenius_panel_art.json)")

    p.add_argument("--stage",
                   choices=["direct", *ALL_STAGES, "all"],
                   default="direct",
                   help="direct: ONE call joining everything already on disk (start here). "
                        "clusters/panels/compare/archive/corpus: the staged flow, which adds "
                        "a call per cluster, per panel, per likely pair of panels and per "
                        "archive record to look at the actual images. all: run them in that order")
    p.add_argument("--panels", nargs="*", metavar="STEM", default=None,
                   help="Limit the panels and archive stages to these panel stems (and the "
                        "compare stage to pairs that involve them)")
    p.add_argument("--pairs-per-panel", type=int, default=2,
                   help="Compare stage: a pair qualifies when each panel is among the other's N nearest on some signal")
    p.add_argument("--max-pairs", type=int, default=100,
                   help="Compare stage: cap on pairs compared (one API call each)")
    p.add_argument("--min-pair-score", type=float, default=0.5,
                   help="Compare stage: drop pairs scoring below this (0-1)")

    p.add_argument("--model", default=DEFAULT_MODEL, help="Claude model to use")
    p.add_argument("--effort", default=DEFAULT_EFFORT,
                   choices=["low", "medium", "high", "xhigh", "max"],
                   help="Reasoning effort — interpretation quality scales with this")
    p.add_argument("--exemplars", type=int, default=4,
                   help="Exemplar crops sent per cluster brief")

    p.add_argument("--resume", action="store_true",
                   help="Skip clusters and panels already written to the output directory")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the layouts and prompts that would be sent; make no API calls")
    p.add_argument("--delay", type=float, default=0.0,
                   help="Seconds to wait between API calls")
    p.add_argument("--heartbeat", type=float, default=15.0,
                   help="Seconds between liveness ticks during a call; 0 disables")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # A full run is dozens of minutes of API calls, and people redirect it to a
    # log. Python block-buffers stdout when it is not a TTY, which would hold
    # every progress line in an 8KB buffer and make a working run look hung.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):        # non-standard stream; not fatal
        pass

    analysis_dir = args.analysis_dir
    if not analysis_dir.exists():
        print(f"ERROR: analysis directory not found: {analysis_dir}")
        return 1

    out_dir = args.out_dir or (analysis_dir / "interpretation")
    store = InterpretationStore(out_dir)
    store.ensure_dirs()

    print(f"Loading corpus from {analysis_dir}")
    corpus = load_corpus(
        analysis_dir,
        embeddings_path=args.embeddings,
        paths_path=args.paths,
        clusters_path=args.clusters,
    )
    scale = corpus_scale(corpus)
    print(f"  {scale['panels']} panels, {scale['motifs']} motifs, "
          f"{scale['clusters']} clusters, {scale['unclustered']} unclustered, "
          f"{scale['labelled']} labelled")

    if not corpus.motifs:
        print("ERROR: no approved motifs found — run the segment/review stages first.")
        return 1
    if corpus.embeddings is None:
        print("  NOTE: no embeddings supplied — cluster cohesion, centroid exemplars, "
              "and family adjacency will be unavailable.")
    else:
        matched, total = corpus.embedding_coverage()
        pct = (100 * matched / total) if total else 0.0
        print(f"  Embeddings joined to {matched}/{total} motifs ({pct:.0f}%)")
        if matched == 0:
            print("  WARNING: nothing joined — the embeddings were almost certainly "
                  "computed from a different run than the approved bboxes on disk. "
                  "Re-run the embedding notebook, or drop --embeddings.")
        elif pct < 60:
            print("  WARNING: low join rate — clusters below the threshold fall back "
                  "to arbitrary exemplars and report no cohesion.")

    stats = compute_cluster_stats(corpus, exemplars=args.exemplars)

    human = sum(1 for m in corpus.motifs if m.is_human_labelled)
    if human:
        print(f"  {human} motifs annotated by a person "
              "(weighted above model-generated labels in the prompts)")

    # Annotation work invalidates the briefs written before it. Naming the
    # affected families turns "re-run everything" into "re-run these three".
    outdated = stale_briefs(store.load_clusters(), stats)
    if outdated:
        print(f"  {len(outdated)} cluster brief(s) predate the current labels: "
              + ", ".join(str(c) for c in outdated))
        print("    Refresh just those:  --stage clusters --resume  after deleting them,"
              "\n    or re-run --stage clusters without --resume to redo all.")

    index = ArchiveIndex()
    if args.stage in ("archive", "all"):
        records_path = args.archive_records or find_records_file(analysis_dir)
        if not records_path.exists():
            print(f"ERROR: archive records not found: {records_path}")
            return 1
        index = ArchiveIndex.load(records_path)
        print(f"  {len(index.records)} archive records from {records_path}")

    interpreter = None
    if not args.dry_run:
        try:
            interpreter = Interpreter(
                model=args.model, effort=args.effort,
                heartbeat=args.heartbeat,
                on_progress=(lambda msg: print(f"      … {msg}"))
                if args.heartbeat > 0 else None,
            )
        except RuntimeError as exc:
            print(f"ERROR: {exc}")
            return 1

        planned = _planned_calls(args, stats, corpus, store, index)
        print(f"\nPlanned API calls: {planned} "
              f"(model={args.model}, effort={args.effort})")
        print("  A panel reading at high effort commonly takes 1-3 minutes; the "
              "model thinks before it writes, so early silence is normal.")
        print("  Every brief and reading is written as soon as it lands — Ctrl-C "
              "is safe, and --resume picks up where it stopped.")

    if args.stage == "direct":
        run_direct(corpus, stats, store, interpreter, args.dry_run)
        print(f"\n{'═' * 68}")
        print("Dry run complete — no API calls made." if args.dry_run
              else f"Interpretation written to {out_dir}")
        return 0

    stages = ALL_STAGES if args.stage == "all" else [args.stage]

    briefs = store.load_clusters()
    readings = store.load_panels()
    comparisons = store.load_comparisons()
    archive_checks = store.load_archive_checks()

    if "clusters" in stages:
        briefs = run_clusters(corpus, stats, store, interpreter,
                              args.resume, args.dry_run, args.delay, args.exemplars)
    if "panels" in stages:
        readings = run_panels(corpus, stats, store, interpreter, briefs,
                              args.panels, args.resume, args.dry_run, args.delay)
    if "compare" in stages:
        comparisons = run_compare(corpus, store, interpreter, readings, args.panels,
                                  args.resume, args.dry_run, args.delay,
                                  args.pairs_per_panel, args.max_pairs, args.min_pair_score)
    if "archive" in stages:
        archive_checks = run_archive(corpus, store, interpreter, readings, index,
                                     args.panels, args.resume, args.dry_run, args.delay)
    if "corpus" in stages:
        current = {s: c for s, c in archive_checks.items()
                   if is_current(c, readings.get(s, {}))}
        if len(current) < len(archive_checks):
            print(f"\n  NOTE: {len(archive_checks) - len(current)} archive check(s) predate "
                  "the current readings and are left out — re-run --stage archive --resume.")
        archive_checks = current
        run_corpus(corpus, store, interpreter, briefs, readings, args.dry_run, comparisons,
                   archive_checks)

    print(f"\n{'═' * 68}")
    print("Dry run complete — no API calls made." if args.dry_run
          else f"Interpretation written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
