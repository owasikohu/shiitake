"""Private filesystem workflow for reviewed evaluation data."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Mapping
from unicodedata import unidata_version

from .catalog import load_catalog
from .dataset import Record, Review, query_body_hash, split_gold
from .io import digest, rows, write_json, write_rows


def load_reviews(path: Path) -> dict[str, Review]:
    reviews = [Review(**row) for row in rows(path)]
    indexed = {item.id: item for item in reviews}
    if len(indexed) != len(reviews):
        raise ValueError("Multiple reviews for the same record")
    return indexed


def review_queue(records: list[Record]) -> list[dict]:
    return [dict(id=record.id, record_sha256=query_body_hash(asdict(record)),
                 reviewer="", reviewed_on="", decision="revise", notes="")
            for record in records]


def seal(drafts: Path, reviews: Path, catalog_path: Path, raw: Path,
         destination: Path, *, seed: str, test_fraction: float) -> None:
    if destination.exists():
        raise ValueError("Seal destination already exists; create a new version")
    evidence = {item["id"]: item for item in rows(raw)}
    records = [Record.parse(row) for row in rows(drafts)]
    review_map = load_reviews(reviews)
    dev, test = split_gold(records, review_map, load_catalog(catalog_path), evidence,
                           seed=seed, test_fraction=test_fraction)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary) / "seal"
        staging.mkdir(mode=0o700)
        hashes = {}
        identifiers = {}
        coverage = {}
        for name, items in (("dev", dev), ("test", test)):
            file = staging / f"{name}.jsonl"
            write_rows(file, [dict(status="gold", record=asdict(item), review=asdict(review_map[item.id]))
                              for item in items])
            hashes[name] = digest(file.read_bytes())
            identifiers[name] = [item.id for item in items]
            coverage[name] = dict(Counter(f"{item.locale}/{item.intent}" for item in items))
        hashes.update(catalog=digest(catalog_path.read_bytes()), evidence=digest(raw.read_bytes()),
                      drafts=digest(drafts.read_bytes()), reviews=digest(reviews.read_bytes()))
        write_json(staging / "manifest.json", {
            "schema_version": 1, "algorithm": "grouped-v1", "seed": seed,
            "test_fraction": test_fraction, "ids": identifiers, "sha256": hashes,
            "coverage": coverage, "query_normalization_ucd_version": unidata_version,
            "unsealed_draft_count": len(records) - len(dev) - len(test),
        })
        staging.rename(destination)


def load_seal(directory: Path, catalog_path: Path, raw: Path, *,
              splits: tuple[str, ...] = ("dev", "test")) -> tuple[list[Record], Mapping]:
    manifest = json.loads((directory / "manifest.json").read_bytes())
    paths = {"catalog": catalog_path, "evidence": raw}
    for name in splits:
        if name not in {"dev", "test"}:
            raise ValueError("Invalid evaluation split")
        paths[name] = directory / f"{name}.jsonl"
    if manifest.get("query_normalization_ucd_version") != unidata_version:
        raise ValueError("Evaluation seal requires the original query normalization Unicode version")
    if manifest["schema_version"] != 1 or any(
        digest(path.read_bytes()) != manifest["sha256"][name] for name, path in paths.items()
    ):
        raise ValueError("Sealed manifest hash mismatch")
    records = []
    catalog = load_catalog(catalog_path)
    for name in splits:
        split = []
        for row in rows(paths[name]):
            record = Record.parse(row["record"])
            record.validate(catalog)
            review = Review(**row["review"])
            review.validate(record)
            if (row["status"] != "gold" or record.origin != "human" or review.decision != "approve"
                    or record.answer == "single" or record.hard_negatives):
                raise ValueError("Invalid gold record")
            split.append(record)
        if not split or [record.id for record in split] != manifest["ids"][name]:
            raise ValueError("Invalid sealed IDs")
        records.extend(split)
    if len({item.id for item in records}) != len(records):
        raise ValueError("Duplicate sealed IDs")
    return records, manifest
