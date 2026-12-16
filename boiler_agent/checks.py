"""Deterministic checks on a final answer, run before the session accepts it."""
from __future__ import annotations

import re

import pandas as pd

UNIT_RE = re.compile(r"(?:equipment|boundary)/[a-z_]+")
CHAIN_RE = re.compile(r"\*\*Source chain:\*\*\s*(.+)")
ARROW_RE = re.compile(r"->|→")


def chain_violations(answer: str, edges: pd.DataFrame) -> list[str]:
    """Links in the answer's source chain that do not follow a directed process edge.

    The chain is read from the first line after "**Source chain:**". Segments are separated by "->";
    a segment may name several parallel units (e.g. "left & right cyclone"). A link is valid when every
    unit in the next segment has an edge (back edges included) from at least one unit in the previous one.
    Chains marked "local" or "undetermined" have nothing to check.
    """
    m = CHAIN_RE.search(answer or "")
    if not m:
        return []
    line = m.group(1)
    segments = [UNIT_RE.findall(seg) for seg in ARROW_RE.split(line)]
    segments = [s for s in segments if s]
    if len(segments) < 2:
        return []
    edge_set = set(zip(edges["source"], edges["target"]))
    bad = []
    for prev, nxt in zip(segments, segments[1:]):
        for v in nxt:
            if v in prev:
                continue
            if not any((u, v) in edge_set for u in prev):
                bad.append(f"{' & '.join(prev)} -> {v}")
    return bad
