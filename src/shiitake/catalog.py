"""Version-pinned catalog selection and deterministic pilot sampling."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from .io import digest, rows, write_json, write_rows

# Narrow symbol blocks where properties alone would omit useful operators.
RANGES = {
    "math": ((0x2070, 0x209F), (0x2150, 0x218F), (0x2200, 0x22FF),
             (0x27C0, 0x27EF), (0x2980, 0x2AFF), (0x1D7CE, 0x1D7D7)),
    "arrows": ((0x2190, 0x21FF), (0x27F0, 0x27FF), (0x2900, 0x297F),
               (0x2B00, 0x2B11), (0x2B30, 0x2B4C)),
    "geometry": ((0x25A0, 0x25FF),),
    "technical": ((0x2300, 0x2335), (0x237B, 0x23CE), (0x2400, 0x243F)),
    "music": ((0x1D100, 0x1D126), (0x1D129, 0x1D16C), (0x2669, 0x266F)),
    "enclosed": ((0x2460, 0x24FF), (0x3251, 0x327E), (0x32B1, 0x32CF)),
    "symbols": ((0x20A0, 0x20CF), (0x2100, 0x214F), (0x2600, 0x26FF),
                (0x2700, 0x27BF)),
}
FAMILIES = {
    "integrals": ("U+222B", "U+222E", "U+222F", "U+2230"),
    "membership": ("U+2208", "U+2209", "U+220B", "U+22F2"),
    "equality": ("U+2260", "U+2261", "U+2248", "U+2245"),
    "checkbox": ("U+2610", "U+2611", "U+2612", "U+2705"),
    "empty-circle": ("U+2205", "U+25CB", "U+29B0"),
    "compatibility-digits": ("U+2460", "U+2776", "U+1D7CF"),
}


def scalar(char: str) -> bool:
    return len(char) == 1 and not 0xD800 <= ord(char) <= 0xDFFF


def codepoint(char: str) -> str:
    if not scalar(char):
        raise ValueError("expected exactly one Unicode scalar value")
    return f"U+{ord(char):04X}"


@dataclass(frozen=True)
class Entry:
    id: str
    char: str
    codepoint: str
    category: str
    unicode_name: str
    selection_reason: str
    version: str

    def __post_init__(self) -> None:
        if self.id != codepoint(self.char) or self.codepoint != self.id:
            raise ValueError(f"Invalid catalog identity {self.id}")
        if self.category[0:1] in {"C", "M", "Z"} or not self.unicode_name or self.unicode_name.startswith("<"):
            raise ValueError(f"Unsupported catalog entry {self.id}")


def ucd_rows(text: str) -> Iterator[tuple[int, str, str, int]]:
    start = None
    for line_no, line in enumerate(text.splitlines(), 1):
        cp, name, category, *_ = line.split(";")
        number = int(cp, 16)
        if name.endswith(", First>"):
            start = number
        elif name.endswith(", Last>"):
            if start is None:
                raise ValueError("UCD range end without start")
            for value in range(start, number + 1):
                yield value, name, category, line_no
            start = None
        else:
            yield number, name, category, line_no
    if start is not None:
        raise ValueError("Unclosed UCD range")


def property_set(text: str, name: str) -> set[int]:
    points = set()
    for line in text.splitlines():
        fields = line.split("#", 1)[0].split(";")
        if len(fields) < 2 or fields[1].strip() != name:
            continue
        endpoints = fields[0].strip().split("..")
        points.update(range(int(endpoints[0], 16), int(endpoints[-1], 16) + 1))
    return points


def build_catalog(data: str, properties: str, emoji_data: str,
                  version: str) -> tuple[list[Entry], dict[str, object]]:
    ignorable = property_set(properties, "Default_Ignorable_Code_Point")
    emoji = property_set(emoji_data, "Emoji_Presentation") - property_set(emoji_data, "Emoji_Component")
    entries = []
    exclusions: Counter[str] = Counter()
    represented = 0
    for number, name, category, _ in ucd_rows(data):
        represented += 1
        if category[0] in {"C", "M", "Z"} or number in ignorable:
            exclusions["default_ignorable" if number in ignorable else category] += 1
            continue
        # Select emoji presentation first, so each entry has one selection stratum.
        group = "emoji" if number in emoji else next(
            (key for key, ranges in RANGES.items() if any(lo <= number <= hi for lo, hi in ranges)), ""
        )
        if not group or name.startswith("<"):
            exclusions["outside_selection"] += 1
            continue
        char = chr(number)
        identifier = codepoint(char)
        entries.append(Entry(identifier, char, identifier, category, name, group, version))
    exclusions["absent_from_ucd"] = 0x110000 - represented
    entries.sort(key=lambda entry: ord(entry.char))
    return entries, {
        "unicode_version": version,
        "count": len(entries),
        "by_category": dict(Counter(entry.category for entry in entries)),
        "by_selection": dict(Counter(entry.selection_reason for entry in entries)),
        "exclusions": dict(exclusions),
    }


def pilot(entries: list[Entry]) -> list[dict[str, str]]:
    by_id = {entry.id: entry for entry in entries}
    selected = {identifier: family for family, members in FAMILIES.items() for identifier in members}
    if missing := selected.keys() - by_id.keys():
        raise ValueError(f"Missing pilot family members: {sorted(missing)}")
    pools: dict[str, list[Entry]] = defaultdict(list)
    for entry in entries:
        if entry.id not in selected:
            pools[entry.selection_reason].append(entry)
    for pool in pools.values():
        pool.sort(key=lambda entry: digest(f"pilot-v1:{entry.id}".encode()))
    groups = sorted(pools)
    while len(selected) < min(300, len(entries)):
        for group in groups:
            if pools[group]:
                selected[pools[group].pop().id] = group
                if len(selected) == 300:
                    break
    return [{"id": entry.id, "stratum": selected[entry.id]} for entry in entries if entry.id in selected]


def load_catalog(path: Path) -> dict[str, Entry]:
    entries = [Entry(**row) for row in rows(path)]
    indexed = {entry.id: entry for entry in entries}
    if len(indexed) != len(entries) or len({entry.version for entry in entries}) != 1:
        raise ValueError("Catalog must have unique IDs and exactly one UCD version")
    return indexed


def export_catalog(directory: Path, entries: list[Entry], report: dict[str, object]) -> None:
    write_rows(directory / "charset.jsonl", (asdict(entry) for entry in entries))
    write_rows(directory / "pilot.jsonl", pilot(entries))
    write_json(directory / "coverage.json", report)
