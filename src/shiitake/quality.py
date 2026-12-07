"""CPU-only validation and audit for generated and structured training records."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Iterable, Mapping

from .catalog import Entry
from .dataset import LeakageKey, Record, Review, leakage_key, normalize, overlap, query_body_hash
from .io import digest, rows, write_json, write_rows


@dataclass(frozen=True)
class Verdict:
    id: str
    tier: str
    flags: tuple[str, ...]
    reasons: tuple[str, ...]


class EvidenceIndex:
    """Independent exact-name lookup with explicit source attribution."""

    def __init__(self, evidence: Iterable[dict], claims: Iterable[dict]):
        self.evidence = {}
        self.index: dict[tuple[str, str], dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for item in evidence:
            if item["id"] in self.evidence:
                raise ValueError(f"Duplicate evidence {item['id']}")
            if item["context"] is not None and digest(item["context"].encode()) != item["span_hash"]:
                raise ValueError(f"Evidence context hash mismatch for {item['id']}")
            self.evidence[item["id"]] = item
        for claim in claims:
            ids = claim["evidence_ids"]
            if not ids or any(
                identifier not in self.evidence
                or self.evidence[identifier]["target"] != claim["target"]
                for identifier in ids
            ):
                raise ValueError("Claim has missing or inconsistent evidence")
            if claim["kind"] in {"canonical_name", "formal_alias", "short_name", "alias"}:
                key = claim["locale"], normalize(claim["text"])
                self.index[key][claim["target"]].update(ids)


def validate_training(
    inputs: list[dict], catalog: Mapping[str, Entry], index: EvidenceIndex,
    held_out: Iterable[Record],
) -> tuple[list[Record], list[Verdict]]:
    held_keys = [leakage_key(item, index.evidence, group_evidence=True) for item in held_out]
    accepted, verdicts = [], []
    counts = Counter(item["id"] for item in inputs if isinstance(item.get("id"), str))
    seen: list[tuple[LeakageKey, str]] = []
    for ordinal, payload in enumerate(inputs, 1):
        flags = set()
        try:
            record = Record.parse(payload)
            record.validate(catalog)
            if counts[record.id] > 1:
                raise ValueError("duplicate training ID")
            if record.answer == "exact":
                raise ValueError("training uses single instead of exact")
            if record.origin == "human":
                raise ValueError("training intake accepts structured or teacher records")
            missing = set(record.evidence_ids) - index.evidence.keys()
            if missing or not record.evidence_ids:
                raise ValueError("missing source evidence")
            if set(record.targets) - {index.evidence[item]["target"] for item in record.evidence_ids}:
                raise ValueError("missing target evidence")
        except (ValueError, TypeError, KeyError) as exc:
            identifier = payload.get("id")
            verdicts.append(Verdict(identifier if isinstance(identifier, str) else f"row:{ordinal}",
                                    "rejected", (), (str(exc),)))
            continue

        key = leakage_key(record, index.evidence, group_evidence=True)
        leaks = sorted({reason for other in held_keys if (reason := overlap(key, other))})
        if leaks:
            verdicts.append(Verdict(record.id, "rejected", (), tuple(f"held_out:{item}" for item in leaks)))
            continue
        method = record.teacher.prompt_revision if record.teacher else record.origin
        query_only = LeakageKey(record.id, key.query, (), ())
        for other, other_method in seen:
            similarity = overlap(query_only, other)
            if similarity in {"exact_query", "copied_query", "near_query"}:
                flags.add("duplicate_query" if similarity == "exact_query" else "near_duplicate_query")
                if method != other_method:
                    flags.add("cross_method_duplicate")
        seen.append((key, method))

        matches = index.index.get((record.locale, key.query), {})
        if not matches:
            flags.add("no_independent_name_match")
        elif set(matches) != set(record.targets):
            flags.add("reverse_retrieval_disagreement")
        if record.answer != "single" or len(matches) > 1:
            flags.add("ambiguity_review")
        if set(record.hard_negatives).intersection(set(record.targets) | set(matches)):
            flags.add("possible_false_hard_negative")
        if record.hard_negatives:
            flags.add("hard_negative_review")
        if record.intent != "name":
            flags.add("semantic_review")
        if matches and any(not ids.intersection(record.evidence_ids) for ids in matches.values()):
            flags.add("claim_evidence_mismatch")
        # Exact, independently documented name/alias examples can be promoted.
        tier = "bronze" if flags else "silver"
        if tier == "silver":
            accepted.append(record)
        verdicts.append(Verdict(record.id, tier, tuple(sorted(flags)), ()))
    return accepted, verdicts


def validate_to_directory(
    generated: Path, catalog_path: Path, raw: Path, claims: Path, attribution: Path,
    seal_dir: Path, output: Path,
) -> None:
    from .catalog import load_catalog
    from .workflows import load_seal

    catalog = load_catalog(catalog_path)
    held_out, seal = load_seal(seal_dir, catalog_path, raw)
    inputs = rows(generated)
    index = EvidenceIndex(rows(raw), rows(claims))
    attributed = json.loads(attribution.read_bytes())
    for name, path in (("raw/evidence.jsonl", raw), ("knowledge/claims.jsonl", claims)):
        if attributed["artifact_sha256"][name] != digest(path.read_bytes()):
            raise ValueError(f"Attribution hash mismatch for {name}")
    sources = attributed["sources"]
    source_ids = {source["id"] for source in sources}
    if any(item["source_id"] not in source_ids for item in index.evidence.values()):
        raise ValueError("Unattributed evidence source")
    accepted, verdicts = validate_training(inputs, catalog, index, held_out)
    accepted_path = output / "accepted" / "train.jsonl"
    report_path = output / "qa" / "verdicts.jsonl"
    if len({generated.resolve(), raw.resolve(), claims.resolve(), accepted_path.resolve(),
            report_path.resolve()}) != 5 or output.resolve().is_relative_to(seal_dir.resolve()):
        raise ValueError("Raw, generated, accepted and sealed inputs require separate locations")
    write_rows(accepted_path, (asdict(record) for record in accepted))
    write_rows(report_path, (asdict(verdict) for verdict in verdicts))
    revisions = set()
    for item in inputs:
        teacher = item.get("teacher")
        if isinstance(teacher, dict):
            model = teacher.get("model_revision")
            prompt = teacher.get("prompt_revision")
            if isinstance(model, str) and isinstance(prompt, str):
                revisions.add((model, prompt))
    write_json(output / "manifest.json", {
        "schema_version": 1,
        "counts": dict(Counter(verdict.tier for verdict in verdicts)),
        "reasons": dict(Counter(reason for verdict in verdicts for reason in verdict.reasons)),
        "flags": dict(Counter(flag for verdict in verdicts for flag in verdict.flags)),
        "sources": sources, "revisions": sorted(revisions),
        "sha256": {name: digest(path.read_bytes()) for name, path in {
            "generated": generated, "catalog": catalog_path, "evidence": raw,
            "claims": claims, "attribution": attribution, "train": accepted_path,
            "verdicts": report_path,
        }.items()},
        "seal_sha256": digest((seal_dir / "manifest.json").read_bytes()),
        "train_ids": [record.id for record in accepted],
        "held_out_counts": {name: len(value) for name, value in seal["ids"].items()},
    })


def audit_sample(records: Iterable[Record], *, per_stratum: int, seed: str) -> list[Record]:
    if per_stratum < 1:
        raise ValueError("per-stratum sample size must be positive")
    strata: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for record in records:
        strata[record.locale, record.intent].append(record)
    return [
        record for _, group in sorted(strata.items())
        for record in sorted(group, key=lambda item: query_body_hash([seed, item.id]))[:per_stratum]
    ]


def audit_report(sample: Iterable[Record], reviews: Mapping[str, Review]) -> dict:
    strata: dict[str, Counter] = defaultdict(Counter)
    failures = []
    for record in sample:
        counts = strata[f"{record.locale}/{record.intent}"]
        review = reviews.get(record.id)
        if review:
            review.validate(record)
            counts[review.decision] += 1
            if review.decision != "approve":
                failures.append({"id": record.id, "notes": review.notes})
        else:
            counts["pending"] += 1
    for counts in strata.values():
        total = counts["approve"] + counts["revise"] + counts["reject"]
        counts["reviewed_precision"] = counts["approve"] / total if total else None
    return {"strata": dict(strata), "failures": failures}
