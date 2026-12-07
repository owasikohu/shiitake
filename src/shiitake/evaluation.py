"""Ranking metrics for reviewed dev/test sets and synthetic smoke fixtures."""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import mean
from typing import Callable, Mapping, Sequence
from time import perf_counter

from .catalog import Entry
from .dataset import Locale, Record

Ranker = Callable[[str, Locale, int], Sequence[str]]


def _percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def evaluate(records: Sequence[Record], ranker: Ranker, catalog: Mapping[str, Entry],
             *, k: int = 5, model_size_bytes: int = 0) -> dict:
    if k < 1 or model_size_bytes < 0 or not records:
        raise ValueError("evaluation requires records, positive k, and nonnegative model size")
    buckets: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for record in records:
        record.validate(catalog)
        started = perf_counter()
        predicted = list(ranker(record.query, record.locale, max(5, k)))
        elapsed = (perf_counter() - started) * 1000
        if (len(predicted) > max(5, k) or len(set(predicted)) != len(predicted)
                or set(predicted) - catalog.keys()):
            raise ValueError(f"Invalid ranking for {record.id}")
        valid = set(record.targets)
        metric = {"latency_ms": elapsed}
        if valid:
            hits = [index for index, identifier in enumerate(predicted, 1) if identifier in valid]
            metric.update({
                "top1": float(bool(hits and hits[0] == 1)),
                "top5": float(bool(hits and hits[0] <= 5)),
                "any_valid_at_k": float(bool(hits and hits[0] <= k)),
                "recall_at_k": sum(index <= k for index in hits) / len(valid),
                "mrr_at_k": 1 / hits[0] if hits and hits[0] <= k else 0.0,
            })
        else:
            metric["no_match_false_positive_rate"] = float(bool(predicted))
        for axis, value in (("all", "all"), ("locale", record.locale),
                            ("intent", record.intent), ("answer", record.answer)):
            buckets[axis, value].append(metric)

    report: dict = {"k": k, "model_size_bytes": model_size_bytes, "groups": {}}
    for (axis, value), samples in sorted(buckets.items()):
        latency = [sample["latency_ms"] for sample in samples]
        names = set().union(*(sample.keys() for sample in samples)) - {"latency_ms"}
        summary = {name: mean(sample[name] for sample in samples if name in sample) for name in sorted(names)}
        summary.update(count=len(samples), answerable=sum("top1" in sample for sample in samples),
                       latency_p50_ms=_percentile(latency, .50), latency_p95_ms=_percentile(latency, .95))
        report["groups"].setdefault(axis, {})[value] = summary
    for axis in ("locale", "intent"):
        samples = list(report["groups"][axis].values())
        names = set().union(*(sample.keys() for sample in samples)) - {
            "count", "answerable", "latency_p50_ms", "latency_p95_ms"
        }
        report[f"macro_by_{axis}"] = {
            name: mean(sample[name] for sample in samples if name in sample) for name in sorted(names)
        }
    return report
