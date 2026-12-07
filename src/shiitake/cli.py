"""Foundation command-line entry points."""
from __future__ import annotations

import argparse
from pathlib import Path
from xml.etree.ElementTree import ParseError

from .catalog import build_catalog, export_catalog, load_catalog
from .evidence import fetch, ingest, load_sources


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


def main() -> None:
    root = parser()
    try:
        run(root.parse_args())
    except (ValueError, OSError, TypeError, KeyError, ParseError) as exc:
        root.exit(2, f"shiitake: {exc}\n")


if __name__ == "__main__":
    main()
