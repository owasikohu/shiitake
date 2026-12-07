"""Hash-checked inputs and source-attributed character claims."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Iterable, Iterator, Mapping
from urllib.error import URLError
from urllib.request import urlopen
from xml.etree import ElementTree

from .catalog import Entry, codepoint, scalar, ucd_rows
from .io import atomic, canonical, digest, write_json, write_rows


@dataclass(frozen=True)
class Source:
    id: str
    url: str
    title: str
    version: str
    version_date: str | None
    language: str
    license: str
    redistribute: bool
    sha256: str


def load_sources(lock: Path) -> dict[str, Source]:
    data = json.loads(lock.read_bytes())
    if data["schema_version"] != 1:
        raise ValueError("Unsupported source lock schema")
    for license_info in data["licenses"].values():
        if digest((lock.parent / license_info["path"]).read_bytes()) != license_info["sha256"]:
            raise ValueError("License hash mismatch")
    sources = [Source(**row) for row in data["sources"]]
    indexed = {source.id: source for source in sources}
    if len(sources) != len(indexed):
        raise ValueError("Duplicate source ID")
    for source in sources:
        if (not re.fullmatch(r"[a-z0-9-]+", source.id)
                or not source.url.startswith("https://")
                or not re.fullmatch(r"[0-9a-f]{64}", source.sha256)
                or source.license not in data["licenses"]):
            raise ValueError(f"Invalid source lock entry {source.id}")
    return indexed


def fetch(source: Source, cache: Path, *, offline: bool = False) -> bytes:
    path = cache / source.id
    if path.exists():
        data = path.read_bytes()
    elif offline:
        raise ValueError(f"Missing cached source {source.id}")
    else:
        try:
            with urlopen(source.url, timeout=30) as response:
                data = response.read()
        except (URLError, TimeoutError) as exc:
            raise ValueError(f"Could not fetch {source.id}: {exc}") from exc
    if digest(data) != source.sha256:
        raise ValueError(f"SHA-256 mismatch for {source.id}; check cache and source lock")
    if not path.exists():
        atomic(path, data)
    return data


@dataclass(frozen=True)
class Evidence:
    id: str
    source_id: str
    target: str
    span: str
    span_hash: str
    context: str | None
    extraction: str


@dataclass(frozen=True)
class Claim:
    target: str
    locale: str
    kind: str
    text: str
    evidence_ids: tuple[str, ...]
    confidence: str


# Adapters yield target, source locator, verbatim context, claim kind, and text.
Fact = tuple[str, str, str, str, str]
_HEADER = re.compile(r"^([0-9A-F]{4,6})\t")
_MAPPING = re.compile(r'^defineSymbol\(\w+, \w+, \w+, "(\\u[0-9a-fA-F]{4})", "(\\\\[A-Za-z]+)"(?:, true)?\);')


def facts(source: Source, text: str, catalog: Mapping[str, Entry]) -> Iterator[Fact]:
    if source.id == "ucd-data":
        lines = text.splitlines()
        for number, name, _, line in ucd_rows(text):
            identifier = f"U+{number:04X}"
            if identifier in catalog:
                yield identifier, f"L{line}", lines[line - 1], "canonical_name", name
    elif source.id == "ucd-names":
        identifier = ""
        for line, content in enumerate(text.splitlines(), 1):
            if match := _HEADER.match(content):
                identifier = f"U+{match[1]}"
            elif content.startswith("@"):
                identifier = ""
            elif identifier in catalog and content.startswith(("\t= ", "\t% ", "\t* ", "\tx ")):
                kind = {"=": "alias", "%": "formal_alias", "*": "usage_note", "x": "cross_reference"}
                yield identifier, f"L{line}", content, kind[content[1]], content[3:].strip()
    elif source.id.startswith("cldr-"):
        root = ElementTree.fromstring(text)
        language = root.find("identity/language")
        if language is None or language.get("type") != source.language:
            raise ValueError(f"CLDR language mismatch in {source.id}")
        for index, node in enumerate(root.findall("annotations/annotation"), 1):
            char = node.get("cp", "")
            if not scalar(char) or codepoint(char) not in catalog or not node.text or node.get("alt"):
                continue
            kind = "short_name" if node.get("type") == "tts" else "keyword"
            context = ElementTree.tostring(node, encoding="unicode").strip()
            for word in node.text.split("|"):
                if (word := word.strip()) and word != "↑↑↑":
                    yield codepoint(char), f"annotation[{index}]", context, kind, word
    elif source.id == "katex-symbols":
        for line, content in enumerate(text.splitlines(), 1):
            if match := _MAPPING.match(content):
                identifier = codepoint(chr(int(match[1][2:], 16)))
                if identifier in catalog:
                    yield identifier, f"L{line}", content, "katex_command", match[2][1:]
    elif source.id == "katex-docs":
        for line, content in enumerate(text.splitlines(), 1):
            if "`\\oint`" in content and "U+222E" in catalog:
                yield "U+222E", f"L{line}", content, "documented_command", "\\oint"
    else:
        raise ValueError(f"No adapter for {source.id}")


def ingest(sources: Iterable[Source], cache: Path, catalog: Mapping[str, Entry],
           directory: Path, *, offline: bool = False, metadata_only: bool = False) -> None:
    evidence = {}
    claims: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    sources = sorted(sources, key=lambda source: source.id)
    for source in sources:
        if source.id.startswith("ucd-") and any(entry.version != source.version for entry in catalog.values()):
            raise ValueError(f"Catalog UCD version differs from {source.id}")
        data = fetch(source, cache, offline=offline)
        if source.id in {"ucd-properties", "ucd-emoji"}:
            continue
        for target, span, context, kind, text in facts(source, data.decode("utf-8"), catalog):
            span_hash = digest(context.encode())
            evidence_id = digest(canonical([source.id, source.sha256, target, span, span_hash]))
            evidence[evidence_id] = Evidence(
                evidence_id, source.id, target, span, span_hash,
                context if source.redistribute and not metadata_only else None, source.id,
            )
            if source.redistribute and not metadata_only:
                claims[target, source.language, kind, text].add(evidence_id)

    confidence = {"canonical_name": "normative", "short_name": "locale_annotation",
                  "keyword": "locale_annotation", "formal_alias": "source_annotation"}
    normalized = [
        Claim(target, locale, kind, text, tuple(sorted(ids)), confidence.get(kind, "source_annotation"))
        for (target, locale, kind, text), ids in sorted(claims.items())
    ]
    exclusive: dict[tuple[str, str, str], list[Claim]] = defaultdict(list)
    for claim in normalized:
        if claim.kind in {"canonical_name", "short_name"}:
            exclusive[claim.target, claim.locale, claim.kind].append(claim)
    conflicts = [dict(target=target, locale=locale, kind=kind, alternatives=[asdict(item) for item in group])
                 for (target, locale, kind), group in exclusive.items() if len(group) > 1]
    # A command that maps to several scalars is contextual and warrants inspection.
    commands: dict[str, list[Claim]] = defaultdict(list)
    for claim in normalized:
        if claim.kind in {"katex_command", "documented_command"}:
            commands[claim.text].append(claim)
    conflicts.extend(dict(command=command, alternatives=[asdict(item) for item in group])
                     for command, group in commands.items() if len({item.target for item in group}) > 1)
    artifacts = {
        "raw/evidence.jsonl": (asdict(evidence[key]) for key in sorted(evidence)),
        "knowledge/claims.jsonl": (asdict(claim) for claim in normalized),
        "knowledge/conflicts.jsonl": iter(conflicts),
    }
    for name, records in artifacts.items():
        write_rows(directory / name, records)
    write_json(directory / "attribution.json", {
        "artifact_sha256": {name: digest((directory / name).read_bytes()) for name in artifacts},
        "sources": [asdict(source) for source in sources], "metadata_only": metadata_only,
        "evidence_count": len(evidence), "claim_count": len(normalized), "conflicts": len(conflicts),
    })
