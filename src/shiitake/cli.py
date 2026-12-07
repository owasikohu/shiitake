"""Foundation command-line entry points."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
from xml.etree.ElementTree import ParseError

from .catalog import build_catalog, export_catalog, load_catalog
from .dataset import Record
from .evaluation import evaluate
from .evidence import fetch, ingest, load_sources
from .io import rows, write_json, write_rows
from .quality import audit_report, audit_sample, validate_to_directory
from .workflows import load_reviews, load_seal, review_queue, seal


def _path(command: argparse.ArgumentParser, name: str, default: str | None = None) -> None:
    command.add_argument(f"--{name}", type=Path, default=default, required=default is None)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="shiitake")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("catalog", "ingest"):
        command = commands.add_parser(name)
        _path(command, "lock", "data/sources.lock.json")
        _path(command, "cache", ".cache/shiitake")
        _path(command, "output", "data" if name == "catalog" else "artifacts/evidence")
        command.add_argument("--offline", action="store_true")
        if name == "ingest":
            _path(command, "catalog", "data/charset.jsonl")
            command.add_argument("--metadata-only", action="store_true")
    review = commands.add_parser("review-queue")
    _path(review, "drafts")
    _path(review, "output")
    sealing = commands.add_parser("seal")
    for name in ("drafts", "reviews", "evidence", "output"):
        _path(sealing, name)
    _path(sealing, "catalog", "data/charset.jsonl")
    sealing.add_argument("--seed", default="eval-v1")
    sealing.add_argument("--test-fraction", type=float, default=.25)
    validation = commands.add_parser("validate")
    for name in ("generated", "evidence", "claims", "attribution", "seal", "output"):
        _path(validation, name)
    _path(validation, "catalog", "data/charset.jsonl")
    scoring = commands.add_parser("evaluate")
    for name in ("seal", "evidence", "output"):
        _path(scoring, name)
    _path(scoring, "catalog", "data/charset.jsonl")
    scoring.add_argument("--split", choices=("dev", "test"), default="dev")
    scoring.add_argument("--k", type=int, default=5)
    scoring.add_argument("--model-size-bytes", type=int, default=0)
    scoring.add_argument("--predictions", type=Path)
    audit = commands.add_parser("audit-sample")
    _path(audit, "generated")
    _path(audit, "output")
    audit.add_argument("--seed", default="audit-v1")
    audit.add_argument("--per-stratum", type=int, default=5)
    report = commands.add_parser("audit-report")
    for name in ("sample", "reviews", "output"):
        _path(report, name)
    return root


def run(args: argparse.Namespace) -> None:
    if args.command in {"catalog", "ingest"}:
        sources = load_sources(args.lock)
        if args.command == "catalog":
            selected = [sources[key] for key in ("ucd-data", "ucd-properties", "ucd-emoji")]
            if len({source.version for source in selected}) != 1:
                raise ValueError("Catalog sources must share a UCD version")
            data, properties, emoji = [
                fetch(source, args.cache, offline=args.offline).decode("utf-8") for source in selected
            ]
            entries, report = build_catalog(data, properties, emoji, selected[0].version)
            report["source_sha256"] = {source.id: source.sha256 for source in selected}
            export_catalog(args.output, entries, report)
        else:
            ingest(sources.values(), args.cache, load_catalog(args.catalog), args.output,
                   offline=args.offline, metadata_only=args.metadata_only)
    elif args.command == "review-queue":
        if args.output.exists():
            raise ValueError("Review output already exists")
        write_rows(args.output, review_queue([Record.parse(row) for row in rows(args.drafts)]))
    elif args.command == "seal":
        seal(args.drafts, args.reviews, args.catalog, args.evidence, args.output,
             seed=args.seed, test_fraction=args.test_fraction)
    elif args.command == "validate":
        validate_to_directory(args.generated, args.catalog, args.evidence, args.claims,
                              args.attribution, args.seal, args.output)
    elif args.command == "evaluate":
        records, manifest = load_seal(args.seal, args.catalog, args.evidence, splits=(args.split,))
        lookup = {}
        if args.predictions:
            prediction_rows = rows(args.predictions)
            by_id = {row["id"]: row["targets"] for row in prediction_rows}
            if len(by_id) != len(prediction_rows) or set(by_id) != {record.id for record in records}:
                raise ValueError("Prediction IDs must match the selected split")
            if any(not isinstance(value, list) or not all(isinstance(item, str) for item in value)
                   for value in by_id.values()):
                raise ValueError("Predictions must be lists of candidate IDs")
            lookup = {(record.query, record.locale): by_id[record.id] for record in records}
            if len(lookup) != len(records):
                raise ValueError("Prediction mode requires distinct query/locale pairs")
        report = evaluate(records, lambda query, locale, limit: lookup.get((query, locale), []),
                          load_catalog(args.catalog), k=args.k, model_size_bytes=args.model_size_bytes)
        report.update(split=args.split, split_sha256=manifest["sha256"][args.split],
                      ranker="predictions" if args.predictions else "empty_dummy",
                      latency_scope="in_process_lookup")
        write_json(args.output, report)
    elif args.command == "audit-sample":
        sample = audit_sample((Record.parse(row) for row in rows(args.generated)),
                              per_stratum=args.per_stratum, seed=args.seed)
        write_rows(args.output, (asdict(item) for item in sample))
    elif args.command == "audit-report":
        write_json(args.output, audit_report((Record.parse(row) for row in rows(args.sample)),
                                             load_reviews(args.reviews)))


def main() -> None:
    root = parser()
    try:
        run(root.parse_args())
    except (ValueError, OSError, TypeError, KeyError, ParseError) as exc:
        root.exit(2, f"shiitake: {exc}\n")


if __name__ == "__main__":
    main()
