"""Typed, candidate- and context-bound evidence. Missing is never false.

Extractors are replaceable and must produce exact offsets into the original
source. Validating a quote/number cannot establish semantic correctness of an
arbitrary extractor; annotation quality remains an explicit external contract.
"""
from dataclasses import dataclass
from typing import Tuple, Any
import math
import re


@dataclass(frozen=True)
class Condition:
    key: str
    kind: str = "category"
    target: Any = "present"
    op: str = "eq"
    unit: str = ""
    context: str = "default"
    hard: bool = True

    def __post_init__(self):
        if self.kind not in ("category", "number", "pattern") or self.op not in ("eq", "le", "ge"):
            raise ValueError("Unknown condition type/operator")
        if self.kind == "category" and self.op != "eq":
            raise ValueError("Categories require equality")
        if self.kind == "number" and (not math.isfinite(float(self.target)) or self.unit not in UNITS):
            raise ValueError("Numeric condition needs a finite target and supported unit")


# base value = scale * raw + offset. Unit dimensions must agree.
UNITS = {"C": ("temperature", 1., 0.), "K": ("temperature", 1., -273.15),
         "Pa": ("pressure", 1., 0.), "MPa": ("pressure", 1e6, 0.),
         "GPa": ("pressure", 1e9, 0.), "mm": ("length", .001, 0.),
         "um": ("length", 1e-6, 0.), "nm": ("length", 1e-9, 0.),
         "s": ("time", 1., 0.), "ms": ("time", .001, 0.),
         "per_hour": ("rate", 1., 0.)}


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    candidates: Tuple[str, ...]
    group: str
    hints: Tuple[str, ...] = ()  # public index metadata, not verified facts
    relevance: float = 0.


@dataclass(frozen=True)
class Fact:
    candidate: str
    key: str
    value: Any
    unit: str
    start: int
    end: int
    context: str = "default"


@dataclass(frozen=True)
class Packet:
    source_id: str
    text: str
    facts: Tuple[Fact, ...]


def classify(condition, fact, text):
    if not (0 <= fact.start < fact.end <= len(text)):
        raise ValueError("Fact needs an exact nonempty source span")
    quote = text[fact.start:fact.end]
    if condition.context != fact.context:
        return "out_of_scope"
    if condition.kind == "pattern":
        if str(fact.value) != quote or re.search(str(condition.target), quote, re.I) is None:
            raise ValueError("Weak lexical annotation does not match its declared rubric")
        return "support"
    if condition.kind == "category":
        if str(fact.value).lower() not in quote.lower():
            raise ValueError("Categorical value is absent from quote")
        matches = str(fact.value).casefold() == str(condition.target).casefold()
    else:
        if fact.unit not in UNITS or not math.isfinite(float(fact.value)):
            raise ValueError("Unknown unit or nonfinite numeric observation")
        src_dim, src_scale, src_offset = UNITS[fact.unit]
        dst_dim, dst_scale, dst_offset = UNITS[condition.unit]
        if src_dim != dst_dim:
            raise ValueError("Incompatible unit dimensions")
        numbers = [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", quote)]
        if not any(math.isclose(v, float(fact.value), rel_tol=1e-9, abs_tol=1e-9) for v in numbers):
            raise ValueError("Numeric observation does not occur in source quote")
        if fact.unit not in quote:
            raise ValueError("Numeric source quote must include its unit")
        value = float(fact.value)*src_scale+src_offset
        target = float(condition.target)*dst_scale+dst_offset
        matches = (value <= target+1e-8 if condition.op == "le" else
                   value >= target-1e-8 if condition.op == "ge" else
                   math.isclose(value, target, rel_tol=1e-8, abs_tol=1e-8))
    return "support" if matches else "conflict"


class Ledger:
    def __init__(self, candidates, conditions, *, min_groups=2):
        if min_groups < 1 or len({c.key for c in conditions}) != len(conditions):
            raise ValueError("Invalid provenance requirement or repeated condition")
        if not conditions or not candidates:
            raise ValueError("Candidates and conditions must be nonempty")
        self.candidates = tuple(candidates)
        self.conditions = {c.key: c for c in conditions}
        self.min_groups = min_groups
        self.entries = []
        self.loaded = set()
        self._cache = {}

    def add(self, source, packet):
        if source.id in self.loaded:
            raise ValueError("Source was already loaded")
        if packet.source_id != source.id or not packet.text.strip():
            raise ValueError("Source callback identity or text mismatch")
        pending = []
        for fact in packet.facts:
            if fact.candidate not in source.candidates or fact.candidate not in self.candidates:
                raise ValueError("Fact is not bound to an indexed candidate")
            if fact.key not in self.conditions:
                raise ValueError("Unexpected condition key")
            status = classify(self.conditions[fact.key], fact, packet.text)
            pending.append(dict(source_id=source.id, group=source.group, candidate=fact.candidate,
                                key=fact.key, status=status, quote=packet.text[fact.start:fact.end],
                                start=fact.start, end=fact.end, context=fact.context,
                                value=fact.value, unit=fact.unit))
        self.loaded.add(source.id)
        self.entries.extend(pending)
        self._cache.clear()

    def evidence(self, candidate, key):
        if (candidate,key) in self._cache:return self._cache[candidate,key]
        rows = [e for e in self.entries if e["candidate"] == candidate and e["key"] == key]
        support = {e["group"] for e in rows if e["status"] == "support"}
        conflict = {e["group"] for e in rows if e["status"] == "conflict"}
        status = "inconsistent" if support and conflict else "conflict" if conflict else "support" if support else "unknown"
        self._cache[candidate,key] = status, support, conflict
        return status, support, conflict

    def groups(self, candidate):
        return {e["group"] for e in self.entries if e["candidate"] == candidate and e["status"] == "support"}

    def complete(self, candidate):
        hard = [k for k,c in self.conditions.items() if c.hard]
        return (all(self.evidence(candidate,k)[0] == "support" for k in hard)
                and len(self.groups(candidate)) >= self.min_groups)

    def support_fraction(self, candidate):
        return sum(self.evidence(candidate,k)[0] == "support" for k in self.conditions)/len(self.conditions)

    def conflict_fraction(self, candidate):
        return sum(self.evidence(candidate,k)[0] in ("conflict","inconsistent") for k in self.conditions)/len(self.conditions)

    def summary(self):
        return {c: {k:self.evidence(c,k)[0] for k in self.conditions} for c in self.candidates}
