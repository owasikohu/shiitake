"""Query records, review attestations, and leakage-aware evaluation splits."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from difflib import SequenceMatcher
import re
from typing import Iterable, Literal, Mapping
import unicodedata

from .catalog import Entry
from .io import canonical, digest

Locale = Literal["ja", "en"]
Intent = Literal["name", "semantic", "visual", "colloquial", "contextual",
                 "hard-confusable", "ambiguous", "out-of-catalog"]
INTENTS = set(Intent.__args__)
HEX = re.compile(r"[0-9a-f]{64}")


def normalize(query: str) -> str:
    folded = unicodedata.normalize("NFKC", query).casefold()
    # Retain symbols and punctuation on their own, since they can express the query.
    words = "".join(char if char.isalnum() else " " for char in folded).split()
    return " ".join(words) if words else " ".join(folded.split())


def query_body_hash(value: object) -> str:
    return digest(canonical(value))


def _strings(value: object) -> bool:
    return (isinstance(value, (tuple, list))
            and all(isinstance(item, str) and item.strip() for item in value)
            and len(set(value)) == len(value))


@dataclass(frozen=True)
class Teacher:
    model_revision: str
    prompt_revision: str
    prompt_family: str
    raw_response_sha256: str
    seed: int
    temperature: float

    def validate(self) -> None:
        if (not all(isinstance(item, str) and item.strip() for item in (
                self.model_revision, self.prompt_revision, self.prompt_family))
                or not isinstance(self.raw_response_sha256, str)
                or not HEX.fullmatch(self.raw_response_sha256)
                or type(self.seed) is not int
                or type(self.temperature) not in {int, float}
                or not 0 <= self.temperature <= 2):
            raise ValueError("invalid teacher provenance")


@dataclass(frozen=True)
class Record:
    id: str
    query: str
    locale: Locale
    targets: tuple[str, ...]
    intent: Intent
    difficulty: Literal["easy", "medium", "hard"]
    notes: str
    answer: Literal["exact", "single", "multi", "unanswerable"]
    origin: Literal["human", "structured", "teacher"]
    author: str
    evidence_ids: tuple[str, ...] = ()
    source_documents: tuple[str, ...] = ()
    source_spans: tuple[str, ...] = ()
    family: str = ""
    hard_negatives: tuple[str, ...] = ()
    teacher: Teacher | None = None

    @classmethod
    def parse(cls, payload: dict) -> Record:
        values = dict(payload)
        for key in ("targets", "evidence_ids", "source_documents", "source_spans", "hard_negatives"):
            if key in values:
                if not _strings(values[key]):
                    raise ValueError(f"{key} must be a list of distinct nonempty strings")
                values[key] = tuple(values[key])
        if values.get("teacher") is not None:
            values["teacher"] = Teacher(**values["teacher"])
        return cls(**values)

    def validate(self, catalog: Mapping[str, Entry]) -> None:
        if not all(isinstance(value, str) for value in (
                self.id, self.query, self.locale, self.intent, self.difficulty,
                self.notes, self.answer, self.origin, self.author, self.family)):
            raise ValueError("expected string fields")
        if not self.id.strip() or not self.query.strip() or not self.author.strip():
            raise ValueError("ID, query and author are required")
        if any(0xD800 <= ord(char) <= 0xDFFF for char in self.query + self.notes):
            raise ValueError("query and notes must be Unicode scalar text")
        if self.locale not in {"ja", "en"} or self.intent not in INTENTS:
            raise ValueError("invalid locale or intent")
        if self.difficulty not in {"easy", "medium", "hard"}:
            raise ValueError("invalid difficulty")
        if not all(_strings(items) for items in (
                self.targets, self.hard_negatives, self.evidence_ids, self.source_documents, self.source_spans)):
            raise ValueError("invalid or duplicated list entries")
        count = len(self.targets)
        if self.answer != ("unanswerable" if count == 0 else "multi" if count > 1 else "exact"):
            if self.answer != "single" or count != 1:
                raise ValueError("answer type conflicts with targets")
        if unknown := (set(self.targets) | set(self.hard_negatives)) - catalog.keys():
            raise ValueError(f"outside the catalog: {sorted(unknown)}")
        if self.origin not in {"human", "structured", "teacher"}:
            raise ValueError("invalid origin")
        if self.origin == "teacher":
            if self.teacher is None:
                raise ValueError("missing teacher provenance")
            self.teacher.validate()
        elif self.teacher is not None:
            raise ValueError("teacher provenance requires teacher origin")
        if any(not HEX.fullmatch(span) for span in self.source_spans):
            raise ValueError("source span hashes must be SHA-256")


@dataclass(frozen=True)
class Review:
    id: str
    record_sha256: str
    reviewer: str
    reviewed_on: str
    decision: Literal["approve", "revise", "reject"]
    notes: str

    def validate(self, record: Record) -> None:
        if (self.id != record.id or self.record_sha256 != query_body_hash(asdict(record))
                or not self.reviewer.strip() or self.reviewer == record.author
                or self.decision not in {"approve", "revise", "reject"}
                or not self.notes.strip()):
            raise ValueError(f"Invalid or stale review for {record.id}")
        date.fromisoformat(self.reviewed_on)


@dataclass(frozen=True)
class LeakageKey:
    id: str
    query: str
    groups: tuple[str, ...]
    spans: tuple[str, ...]


def leakage_key(record: Record, evidence: Mapping[str, Mapping] | None = None, *,
                group_evidence: bool = False) -> LeakageKey:
    citations = [evidence[item] for item in record.evidence_ids if evidence and item in evidence]
    groups = {f"document:{value}" for value in record.source_documents}
    if group_evidence:
        groups.update(f"document:{item['source_id']}" for item in citations
                      if item["source_id"] == "katex-docs")
    if record.family:
        groups.add(f"family:{record.family}")
    if record.teacher:
        groups.add(f"family:{record.teacher.prompt_family}")
    spans = set(record.source_spans) | {item["span_hash"] for item in citations}
    return LeakageKey(record.id, normalize(record.query), tuple(sorted(groups)), tuple(sorted(spans)))


def overlap(left: LeakageKey, right: LeakageKey) -> str | None:
    if left.id == right.id:
        return "duplicate_id"
    if left.query == right.query:
        return "exact_query"
    if set(left.groups).intersection(right.groups):
        return "document_or_family"
    if set(left.spans).intersection(right.spans):
        return "source_span"
    shorter, longer = sorted((left.query, right.query), key=len)
    if len(shorter) >= 8 and shorter in longer:
        return "copied_query"
    if (len(shorter) >= 5 and len(shorter) / len(longer) >= 0.73
            and SequenceMatcher(None, shorter, longer, autojunk=False).ratio() >= 0.85):
        return "near_query"
    return None


def split_gold(records: Iterable[Record], reviews: Mapping[str, Review],
               catalog: Mapping[str, Entry], evidence: Mapping[str, Mapping],
               *, seed: str, test_fraction: float = 0.25) -> tuple[list[Record], list[Record]]:
    if not 0 < test_fraction < 1:
        raise ValueError("test fraction must be between 0 and 1")
    approved = []
    seen = set()
    for record in sorted(records, key=lambda item: item.id):
        record.validate(catalog)
        if record.id in seen:
            raise ValueError(f"Duplicate evaluation ID {record.id}")
        seen.add(record.id)
        if record.origin != "human" or record.answer == "single" or record.hard_negatives:
            raise ValueError(f"Invalid evaluation draft {record.id}")
        cited = [evidence.get(identifier) for identifier in record.evidence_ids]
        if any(item is None for item in cited) or not set(record.targets).issubset(
                {item["target"] for item in cited if item is not None}):
            raise ValueError(f"Missing target evidence for {record.id}")
        review = reviews.get(record.id)
        if review:
            review.validate(record)
            if review.decision == "approve":
                approved.append(record)
    if reviews.keys() - seen:
        raise ValueError("Reviews refer to unknown evaluation IDs")

    # Connected components keep transitive query/family/span relations together.
    keys = [leakage_key(record, evidence, group_evidence=True) for record in approved]
    parent = list(range(len(keys)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, key in enumerate(keys):
        for previous in range(index):
            if overlap(key, keys[previous]):
                parent[root(index)] = root(previous)
    groups: dict[int, list[Record]] = defaultdict(list)
    for index, record in enumerate(approved):
        groups[root(index)].append(record)
    dev, test = [], []
    ordered = sorted(groups.values(), key=lambda group: query_body_hash([seed, [item.id for item in group]]))
    if len(ordered) < 2:
        raise ValueError("At least two independent approved groups are needed to seal evaluation")
    target = len(approved) * test_fraction
    # Leave at least one complete group in dev, even for small collections.
    for group in ordered[:-1]:
        if not test or abs(len(test) + len(group) - target) < abs(len(test) - target):
            test.extend(group)
        else:
            dev.extend(group)
    dev.extend(ordered[-1])
    return sorted(dev, key=lambda row: row.id), sorted(test, key=lambda row: row.id)
