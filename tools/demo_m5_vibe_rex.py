#!/usr/bin/env python3
"""Sparkles Mistral 5 Nano + Mistral Vibe Real Coding-Agent Concurrency Scaling Demo Recorder.

Launches a local `sparkles_server --arch m5` instance (canonical zero-flag R5 MSE-NVFP4
defaults), runs one silent warmup request to guarantee zero lazy CUDA graph captures, and
then records a live multi-wave Mistral Vibe (`vibe`) coding-agent concurrency scaling demo
(`1x -> 2x -> 4x -> 8x [-> 16x]`) onto a 4-pane native Rex board (`tools/rex_board.py`).

Each concurrent Vibe agent runs in an isolated temporary `VIBE_HOME` (never touching
`~/.vibe/`) and its own temporary sandbox pre-seeded with a distinct coding task
(`solution.py` with real bugs + stdlib `unittest` suite `test_task.py`). After each agent
finishes, the harness verifies `test_task.py` integrity and runs `python3 -m unittest`
independently for ground-truth PASS/FAIL scoring.

Replay any recorded `board.jsonl` deterministically in Rex:
    python3 tools/rex_board.py replay <out-dir>/board.jsonl --speed 1.0 --session sparkles --hold 30
"""

from __future__ import annotations

import argparse
import atexit
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.rex_board import (
    BoardEmitter,
    DEFAULT_SESSION,
    Grid,
    H,
    LayoutNode,
    Pane,
    RexBoardContext,
    V,
    atomic_write_text,
    collect_panes,
    load_board_events,
    poll_gb10_telemetry,
    serialize_layout,
)


# ============================================================================
# 16 Distinct Self-Verifying Coding Tasks (Stdlib-Only unittest)
# ============================================================================

@dataclass(frozen=True)
class CodingTask:
    slug: str
    title: str
    starter_py: str
    test_py: str
    mock_fix_py: str


CODING_TASKS: tuple[CodingTask, ...] = (
    CodingTask(
        slug="lru",
        title="LRU Cache with TTL",
        starter_py='''"""LRU Cache with per-entry TTL expiration."""
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity: int, clock=None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._clock = clock or (lambda: 0.0)
        self._data: OrderedDict = OrderedDict()

    def get(self, key):
        """Return value if present and not expired; mark as MRU. Return None if missing/expired."""
        if key not in self._data:
            return None
        val, expires_at = self._data[key]
        # BUG: misses TTL expiration check and fails to move key to MRU
        return val

    def put(self, key, value, ttl: float | None = None) -> None:
        """Insert or update key with optional ttl seconds; evict LRU entry if over capacity."""
        expires_at = None if ttl is None else self._clock() + ttl
        self._data[key] = (value, expires_at)
        # BUG: does not move updated key to end or purge expired entries before evicting
        if len(self._data) > self.capacity:
            self._data.popitem(last=True)  # BUG: pops MRU instead of LRU
''',
        test_py='''import unittest
from solution import LRUCache


class TestLRUCache(unittest.TestCase):
    def test_evicts_lru_and_updates_recency(self):
        t = [0.0]
        c = LRUCache(2, clock=lambda: t[0])
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)  # "a" becomes MRU, "b" is LRU
        c.put("c", 3)                    # must evict "b"
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.get("c"), 3)

    def test_ttl_expiration(self):
        t = [10.0]
        c = LRUCache(2, clock=lambda: t[0])
        c.put("x", 42, ttl=5.0)
        t[0] = 14.9
        self.assertEqual(c.get("x"), 42)
        t[0] = 15.0
        self.assertIsNone(c.get("x"))

    def test_expired_entry_purged_before_eviction(self):
        t = [0.0]
        c = LRUCache(2, clock=lambda: t[0])
        c.put("a", 1, ttl=2.0)
        c.put("b", 2, ttl=10.0)
        t[0] = 3.0
        c.put("c", 3)  # "a" expired so "b" should NOT be evicted
        self.assertEqual(c.get("b"), 2)
        self.assertEqual(c.get("c"), 3)

    def test_update_existing_moves_to_mru(self):
        t = [0.0]
        c = LRUCache(2, clock=lambda: t[0])
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)
        c.put("c", 3)
        self.assertEqual(c.get("a"), 10)
        self.assertIsNone(c.get("b"))


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity: int, clock=None):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._clock = clock or (lambda: 0.0)
        self._data: OrderedDict = OrderedDict()

    def _purge_expired(self) -> None:
        now = self._clock()
        expired = [k for k, (_, exp) in self._data.items() if exp is not None and now >= exp]
        for k in expired:
            del self._data[k]

    def get(self, key):
        if key not in self._data:
            return None
        val, expires_at = self._data[key]
        if expires_at is not None and self._clock() >= expires_at:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return val

    def put(self, key, value, ttl: float | None = None) -> None:
        self._purge_expired()
        expires_at = None if ttl is None else self._clock() + ttl
        self._data[key] = (value, expires_at)
        self._data.move_to_end(key)
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)
''',
    ),
    CodingTask(
        slug="intervals",
        title="Interval Merger",
        starter_py='''"""Closed interval merge, insert, and total covered length utilities."""


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge all overlapping or touching closed intervals [s, e] and return sorted list."""
    if not intervals:
        return []
    # BUG: forgets to sort and fails to merge touching intervals (s <= cur_e)
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s < pe:
            merged[-1] = (ps, e)  # BUG: overwrites pe even when e < pe
        else:
            merged.append((s, e))
    return merged


def insert_interval(
    intervals: list[tuple[int, int]], new_interval: tuple[int, int]
) -> list[tuple[int, int]]:
    """Insert new_interval into intervals and return merged sorted list."""
    return merge_intervals(list(intervals) + [new_interval])


def covered_length(intervals: list[tuple[int, int]]) -> int:
    """Return total unique span covered by the union of intervals."""
    return sum(e - s for s, e in merge_intervals(intervals))
''',
        test_py='''import unittest
from solution import covered_length, insert_interval, merge_intervals


class TestIntervals(unittest.TestCase):
    def test_unsorted_overlapping_and_contained(self):
        self.assertEqual(merge_intervals([(5, 10), (1, 8), (2, 4)]), [(1, 10)])

    def test_touching_intervals_merge(self):
        self.assertEqual(merge_intervals([(1, 3), (3, 5), (7, 9)]), [(1, 5), (7, 9)])

    def test_insert_interval(self):
        self.assertEqual(insert_interval([(1, 2), (6, 9)], (2, 6)), [(1, 9)])
        self.assertEqual(insert_interval([], (4, 7)), [(4, 7)])

    def test_covered_length(self):
        self.assertEqual(covered_length([(1, 5), (2, 3), (5, 8), (10, 12)]), 9)
        self.assertEqual(covered_length([]), 0)


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted((min(s, e), max(s, e)) for s, e in intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def insert_interval(intervals: list[tuple[int, int]], new_interval: tuple[int, int]) -> list[tuple[int, int]]:
    return merge_intervals(list(intervals) + [new_interval])


def covered_length(intervals: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in merge_intervals(intervals))
''',
    ),
    CodingTask(
        slug="jpath",
        title="JSON Path Query",
        starter_py='''"""Lightweight JSON path query engine supporting dotted keys, [idx], [-idx], and [*]."""


def query(data, path: str) -> list:
    """Evaluate a path like 'users[*].scores[-1]' against nested dicts/lists.

    Always returns a list of matched values (empty list if path does not match).
    Supports optional leading '$.' prefix, dotted keys, integer indices (including negative),
    and '[*]' wildcard over lists.
    """
    # BUG: naive split on '.' fails on '[0]', '[-1]', '[*]', and leading '$.'
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return []
    return [cur]
''',
        test_py='''import unittest
from solution import query


class TestJsonPath(unittest.TestCase):
    def setUp(self):
        self.doc = {
            "store": {
                "books": [
                    {"title": "A", "price": 10, "tags": ["sci", "classic"]},
                    {"title": "B", "price": 20, "tags": ["tech"]},
                    {"title": "C", "price": 15, "tags": ["math", "alg"]},
                ]
            }
        }

    def test_dotted_and_index(self):
        self.assertEqual(query(self.doc, "store.books[1].title"), ["B"])
        self.assertEqual(query(self.doc, "$.store.books[-1].price"), [15])

    def test_wildcard_list(self):
        self.assertEqual(query(self.doc, "store.books[*].title"), ["A", "B", "C"])
        self.assertEqual(query(self.doc, "store.books[*].tags[-1]"), ["classic", "tech", "alg"])

    def test_out_of_bounds_and_missing(self):
        self.assertEqual(query(self.doc, "store.books[99].title"), [])
        self.assertEqual(query(self.doc, "store.missing[*].x"), [])

    def test_root_list(self):
        self.assertEqual(query([{"k": 1}, {"k": 2}], "[*].k"), [1, 2])


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''import re

_TOKEN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*)|\\[(\\*|-?\\d+)\\]")


def query(data, path: str) -> list:
    p = path.strip()
    if p.startswith("$."):
        p = p[2:]
    elif p.startswith("$"):
        p = p[1:]
    if not p:
        return [data]
    tokens = []
    for m in _TOKEN_RE.finditer(p):
        if m.group(1) is not None:
            tokens.append(("key", m.group(1)))
        elif m.group(2) == "*":
            tokens.append(("wild", None))
        else:
            tokens.append(("idx", int(m.group(2))))
    current = [data]
    for kind, val in tokens:
        nxt = []
        for item in current:
            if kind == "key":
                if isinstance(item, dict) and val in item:
                    nxt.append(item[val])
            elif kind == "wild":
                if isinstance(item, list):
                    nxt.extend(item)
            elif kind == "idx":
                if isinstance(item, list) and -len(item) <= val < len(item):
                    nxt.append(item[val])
        current = nxt
        if not current:
            break
    return current
''',
    ),
    CodingTask(
        slug="toposort",
        title="Topological Sort + Cycle Check",
        starter_py='''"""Deterministic lexicographical topological sort with cycle detection."""


def topo_sort(graph: dict[str, list[str]]) -> list[str]:
    """Return lexicographically smallest topological ordering of directed graph.

    graph maps each node -> list of nodes that depend on it (directed edges u -> v).
    Nodes appearing only as targets must also be included in the result.
    Raises ValueError if the graph contains any cycle.
    """
    # BUG: ignores target-only nodes, does not pick lexicographically smallest ready node,
    # and fails to detect cycles.
    visited = set()
    order = []

    def dfs(u):
        visited.add(u)
        for v in graph.get(u, []):
            if v not in visited:
                dfs(v)
        order.append(u)

    for u in graph:
        if u not in visited:
            dfs(u)
    return order
''',
        test_py='''import unittest
from solution import topo_sort


class TestTopoSort(unittest.TestCase):
    def test_lexicographical_kahn_order(self):
        g = {"b": ["d"], "a": ["c"], "c": ["d"], "d": []}
        self.assertEqual(topo_sort(g), ["a", "b", "c", "d"])

    def test_includes_target_only_nodes(self):
        g = {"a": ["b", "c"], "b": ["d"]}
        self.assertEqual(topo_sort(g), ["a", "b", "c", "d"])

    def test_cycle_raises_value_error(self):
        with self.assertRaises(ValueError):
            topo_sort({"a": ["b"], "b": ["c"], "c": ["a"]})

    def test_self_loop_raises_value_error(self):
        with self.assertRaises(ValueError):
            topo_sort({"x": ["x"]})

    def test_duplicate_edges_handled(self):
        g = {"a": ["b", "b"], "b": ["c"]}
        self.assertEqual(topo_sort(g), ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''import heapq


def topo_sort(graph: dict[str, list[str]]) -> list[str]:
    nodes = set(graph.keys())
    adj: dict[str, set[str]] = {}
    for u, nbrs in graph.items():
        s = set(nbrs)
        adj[u] = s
        nodes.update(s)
    indeg = {u: 0 for u in nodes}
    for u, nbrs in adj.items():
        for v in nbrs:
            indeg[v] += 1
    heap = [u for u, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    out = []
    while heap:
        u = heapq.heappop(heap)
        out.append(u)
        for v in adj.get(u, ()):
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    if len(out) != len(nodes):
        raise ValueError("cycle detected in graph")
    return out
''',
    ),
    CodingTask(
        slug="ratelimit",
        title="Token-Bucket Rate Limiter",
        starter_py='''"""Token-bucket rate limiter with injectable clock."""


class TokenBucket:
    def __init__(self, rate: float, capacity: float, clock=None):
        """Create a bucket refilling at `rate` tokens/sec up to `capacity` tokens (starts full)."""
        if rate <= 0 or capacity <= 0:
            raise ValueError("rate and capacity must be positive")
        self.rate = float(rate)
        self.capacity = float(capacity)
        self._clock = clock or (lambda: 0.0)
        self._tokens = float(capacity)
        self._last = float(self._clock())

    def allow(self, tokens: float = 1.0) -> bool:
        """Consume `tokens` if available (after refilling) and return True; else return False."""
        # BUG: never refills tokens based on elapsed time and never caps at capacity
        if self._tokens >= tokens:
            self._tokens -= tokens
            return True
        return False

    def retry_after(self, tokens: float = 1.0) -> float:
        """Return seconds to wait until `tokens` will be available (0.0 if ready now).

        Raises ValueError if tokens > capacity.
        """
        # BUG: ignores capacity check and returns wrong value
        return 0.0
''',
        test_py='''import unittest
from solution import TokenBucket


class TestTokenBucket(unittest.TestCase):
    def test_burst_and_refill(self):
        t = [0.0]
        tb = TokenBucket(rate=2.0, capacity=4.0, clock=lambda: t[0])
        self.assertTrue(tb.allow(3.0))
        self.assertFalse(tb.allow(2.0))
        t[0] = 0.5  # +1.0 token -> 2.0 available
        self.assertTrue(tb.allow(2.0))
        self.assertFalse(tb.allow(0.5))

    def test_capacity_cap(self):
        t = [0.0]
        tb = TokenBucket(rate=10.0, capacity=5.0, clock=lambda: t[0])
        t[0] = 100.0
        self.assertFalse(tb.allow(6.0))
        self.assertTrue(tb.allow(5.0))

    def test_retry_after(self):
        t = [0.0]
        tb = TokenBucket(rate=4.0, capacity=4.0, clock=lambda: t[0])
        self.assertTrue(tb.allow(4.0))
        self.assertAlmostEqual(tb.retry_after(2.0), 0.5, places=6)
        t[0] = 0.25  # +1 token
        self.assertAlmostEqual(tb.retry_after(2.0), 0.25, places=6)
        t[0] = 1.0
        self.assertAlmostEqual(tb.retry_after(2.0), 0.0, places=6)

    def test_retry_after_exceeds_capacity(self):
        tb = TokenBucket(rate=1.0, capacity=3.0, clock=lambda: 0.0)
        with self.assertRaises(ValueError):
            tb.retry_after(5.0)


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''class TokenBucket:
    def __init__(self, rate: float, capacity: float, clock=None):
        if rate <= 0 or capacity <= 0:
            raise ValueError("rate and capacity must be positive")
        self.rate = float(rate)
        self.capacity = float(capacity)
        self._clock = clock or (lambda: 0.0)
        self._tokens = float(capacity)
        self._last = float(self._clock())

    def _refill(self) -> None:
        now = float(self._clock())
        dt = max(0.0, now - self._last)
        self._tokens = min(self.capacity, self._tokens + dt * self.rate)
        self._last = now

    def allow(self, tokens: float = 1.0) -> bool:
        self._refill()
        if self._tokens + 1e-12 >= tokens:
            self._tokens = max(0.0, self._tokens - tokens)
            return True
        return False

    def retry_after(self, tokens: float = 1.0) -> float:
        if tokens > self.capacity:
            raise ValueError("requested tokens exceed capacity")
        self._refill()
        deficit = tokens - self._tokens
        return 0.0 if deficit <= 0.0 else deficit / self.rate
''',
    ),
    CodingTask(
        slug="rle",
        title="RLE and Delta Codec",
        starter_py='''"""Lossless run-length encoding (for lists/strings) and integer delta codec."""


def encode_rle(seq) -> list[tuple]:
    """Encode a sequence into list of (item, count) runs. Empty seq -> []."""
    if not seq:
        return []
    # BUG: drops final run
    out = []
    cur = seq[0]
    cnt = 1
    for x in seq[1:]:
        if x == cur:
            cnt += 1
        else:
            out.append((cur, cnt))
            cur = x
            cnt = 1
    return out


def decode_rle(runs: list[tuple]) -> list:
    """Decode list of (item, count) runs into a flat list. Reject negative count with ValueError."""
    out = []
    for item, cnt in runs:
        out.extend([item] * cnt)
    return out


def delta_encode(nums: list[int]) -> list[int]:
    """Return [nums[0], nums[1]-nums[0], nums[2]-nums[1], ...] (or [] if empty)."""
    if not nums:
        return []
    # BUG: subtracts nums[0] from every element instead of previous element
    return [nums[0]] + [x - nums[0] for x in nums[1:]]


def delta_decode(deltas: list[int]) -> list[int]:
    """Inverse of delta_encode."""
    if not deltas:
        return []
    out = [deltas[0]]
    for d in deltas[1:]:
        out.append(out[-1] + d)
    return out
''',
        test_py='''import unittest
from solution import decode_rle, delta_decode, delta_encode, encode_rle


class TestRleDelta(unittest.TestCase):
    def test_rle_roundtrip(self):
        self.assertEqual(encode_rle("aaabbc"), [("a", 3), ("b", 2), ("c", 1)])
        self.assertEqual(decode_rle(encode_rle([1, 1, 2, 3, 3, 3])), [1, 1, 2, 3, 3, 3])
        self.assertEqual(encode_rle([]), [])
        self.assertEqual(decode_rle([]), [])

    def test_rle_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            decode_rle([("a", -2)])

    def test_delta_roundtrip(self):
        vals = [100, 105, 102, 102, 90, 120]
        enc = delta_encode(vals)
        self.assertEqual(enc, [100, 5, -3, 0, -12, 30])
        self.assertEqual(delta_decode(enc), vals)
        self.assertEqual(delta_encode([]), [])
        self.assertEqual(delta_decode([]), [])


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''def encode_rle(seq) -> list[tuple]:
    if not seq:
        return []
    out = []
    cur = seq[0]
    cnt = 1
    for x in seq[1:]:
        if x == cur:
            cnt += 1
        else:
            out.append((cur, cnt))
            cur = x
            cnt = 1
    out.append((cur, cnt))
    return out


def decode_rle(runs: list[tuple]) -> list:
    out = []
    for item, cnt in runs:
        if cnt < 0:
            raise ValueError("negative run count")
        out.extend([item] * cnt)
    return out


def delta_encode(nums: list[int]) -> list[int]:
    if not nums:
        return []
    return [nums[0]] + [nums[i] - nums[i - 1] for i in range(1, len(nums))]


def delta_decode(deltas: list[int]) -> list[int]:
    if not deltas:
        return []
    out = [deltas[0]]
    for d in deltas[1:]:
        out.append(out[-1] + d)
    return out
''',
    ),
    CodingTask(
        slug="cron",
        title="Cron Expression Matcher",
        starter_py='''"""5-field cron matcher: minute(0-59) hour(0-23) dom(1-31) month(1-12) dow(0-6, Sun=0)."""
from datetime import datetime


def matches(expr: str, dt: datetime) -> bool:
    """Return True if datetime `dt` matches 5-field cron `expr`.

    Each field supports '*', '*/step', 'n', 'a-b', 'a-b/step', and comma-separated lists.
    Day-of-week uses cron convention: Sunday=0, Monday=1, ..., Saturday=6 (7 also means Sunday).
    Raises ValueError for invalid field count or out-of-range values.
    """
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError("cron expression must have 5 fields")
    # BUG: only handles '*' and exact integer match, and uses Python weekday() directly
    vals = [dt.minute, dt.hour, dt.day, dt.month, dt.weekday()]
    for field, val in zip(parts, vals):
        if field == "*":
            continue
        if int(field) != val:
            return False
    return True
''',
        test_py='''from datetime import datetime
import unittest
from solution import matches


class TestCronMatcher(unittest.TestCase):
    def test_step_and_range(self):
        dt = datetime(2026, 3, 15, 14, 30)  # Sunday
        self.assertTrue(matches("*/15 9-17 * * 0", dt))
        self.assertTrue(matches("*/15 9-17 * * 7", dt))
        self.assertFalse(matches("*/15 9-17 * * 1-5", dt))

    def test_lists_and_range_step(self):
        dt = datetime(2026, 3, 16, 10, 4)  # Monday (dow=1)
        self.assertTrue(matches("0,2-6/2 8,10,12 16 3 1", dt))
        self.assertFalse(matches("0,2-6/2 8,10,12 16 3 2", dt))

    def test_invalid_expr(self):
        with self.assertRaises(ValueError):
            matches("* * *", datetime(2026, 1, 1, 0, 0))
        with self.assertRaises(ValueError):
            matches("60 * * * *", datetime(2026, 1, 1, 0, 0))


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''from datetime import datetime


def _expand_field(field: str, lo: int, hi: int, is_dow: bool = False) -> set[int]:
    out: set[int] = set()
    max_hi = 7 if is_dow else hi
    for part in field.split(","):
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError("step must be positive")
        else:
            base, step = part, 1
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a_s, b_s = base.split("-", 1)
            start, end = int(a_s), int(b_s)
            if start < lo or end > max_hi or start > end:
                raise ValueError(f"range out of bounds: {part}")
        else:
            v = int(base)
            if v < lo or v > max_hi:
                raise ValueError(f"value out of bounds: {part}")
            start, end = v, v
        for v in range(start, end + 1, step):
            out.add(0 if (is_dow and v == 7) else v)
    return out


def matches(expr: str, dt: datetime) -> bool:
    parts = expr.split()
    if len(parts) != 5:
        raise ValueError("cron expression must have 5 fields")
    dow = (dt.weekday() + 1) % 7
    specs = [
        (parts[0], dt.minute, 0, 59, False),
        (parts[1], dt.hour, 0, 23, False),
        (parts[2], dt.day, 1, 31, False),
        (parts[3], dt.month, 1, 12, False),
        (parts[4], dow, 0, 6, True),
    ]
    return all(val in _expand_field(f, lo, hi, is_dow) for f, val, lo, hi, is_dow in specs)
''',
    ),
    CodingTask(
        slug="trie",
        title="Prefix Trie with Wildcards",
        starter_py='''"""Prefix Trie supporting exact lookup, prefix check, and single-char '.' wildcard match."""


class Trie:
    def __init__(self):
        self._root = {}

    def insert(self, word: str) -> None:
        node = self._root
        for ch in word:
            node = node.setdefault(ch, {})
        node["$"] = True

    def search(self, word: str) -> bool:
        """Return True iff exact word was inserted."""
        node = self._root
        for ch in word:
            if ch not in node:
                return False
            node = node[ch]
        return True  # BUG: returns True for non-word prefixes

    def starts_with(self, prefix: str) -> bool:
        """Return True iff any inserted word starts with prefix."""
        node = self._root
        for ch in prefix:
            if ch not in node:
                return False
            node = node[ch]
        return True

    def match(self, pattern: str) -> list[str]:
        """Return sorted list of inserted words matching pattern ('.' matches any single char)."""
        # BUG: does not handle '.' wildcard
        return [pattern] if self.search(pattern) else []
''',
        test_py='''import unittest
from solution import Trie


class TestTrie(unittest.TestCase):
    def setUp(self):
        self.t = Trie()
        for w in ["cat", "car", "cart", "dog", "dot", "cut"]:
            self.t.insert(w)

    def test_search_vs_prefix(self):
        self.assertTrue(self.t.search("car"))
        self.assertFalse(self.t.search("ca"))
        self.assertTrue(self.t.starts_with("ca"))
        self.assertFalse(self.t.starts_with("z"))

    def test_wildcard_match(self):
        self.assertEqual(self.t.match("c.t"), ["cat", "cut"])
        self.assertEqual(self.t.match("..t"), ["cat", "cut", "dot"])
        self.assertEqual(self.t.match("c..t"), ["cart"])
        self.assertEqual(self.t.match("..."), ["car", "cat", "cut", "dog", "dot"])
        self.assertEqual(self.t.match("x.z"), [])


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''class Trie:
    def __init__(self):
        self._root: dict = {}

    def insert(self, word: str) -> None:
        node = self._root
        for ch in word:
            node = node.setdefault(ch, {})
        node["$"] = True

    def search(self, word: str) -> bool:
        node = self._root
        for ch in word:
            if ch not in node:
                return False
            node = node[ch]
        return bool(node.get("$"))

    def starts_with(self, prefix: str) -> bool:
        node = self._root
        for ch in prefix:
            if ch not in node:
                return False
            node = node[ch]
        return True

    def match(self, pattern: str) -> list[str]:
        results: list[str] = []

        def dfs(node: dict, idx: int, chars: list[str]) -> None:
            if idx == len(pattern):
                if node.get("$"):
                    results.append("".join(chars))
                return
            ch = pattern[idx]
            if ch == ".":
                for k, nxt in node.items():
                    if k != "$":
                        chars.append(k)
                        dfs(nxt, idx + 1, chars)
                        chars.pop()
            elif ch in node:
                chars.append(ch)
                dfs(node[ch], idx + 1, chars)
                chars.pop()

        dfs(self._root, 0, [])
        return sorted(results)
''',
    ),
    CodingTask(
        slug="dijkstra",
        title="Dijkstra Shortest Path",
        starter_py='''"""Dijkstra shortest-path solver for non-negative weighted directed graphs."""


def shortest_path(
    graph: dict[str, list[tuple[str, float]]], start: str, end: str
) -> tuple[float | None, list[str]]:
    """Return (total_distance, path_nodes) from start to end, or (None, []) if unreachable.

    Raises ValueError if any edge reachable or present in graph has negative weight.
    """
    # BUG: uses unweighted BFS instead of priority-queue Dijkstra and misses negative weight check
    queue = [(start, 0.0, [start])]
    seen = {start}
    while queue:
        node, dist, path = queue.pop(0)
        if node == end:
            return dist, path
        for nxt, w in graph.get(node, []):
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, dist + w, path + [nxt]))
    return None, []
''',
        test_py='''import unittest
from solution import shortest_path


class TestDijkstra(unittest.TestCase):
    def test_weighted_beats_fewer_hops(self):
        g = {
            "A": [("B", 10), ("C", 2)],
            "C": [("D", 2)],
            "D": [("B", 2)],
            "B": [],
        }
        dist, path = shortest_path(g, "A", "B")
        self.assertEqual(dist, 6)
        self.assertEqual(path, ["A", "C", "D", "B"])

    def test_unreachable(self):
        self.assertEqual(shortest_path({"A": [("B", 1)], "C": []}, "A", "C"), (None, []))

    def test_start_equals_end(self):
        self.assertEqual(shortest_path({"A": []}, "A", "A"), (0, ["A"]))

    def test_negative_weight_raises(self):
        with self.assertRaises(ValueError):
            shortest_path({"A": [("B", -1)]}, "A", "B")


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''import heapq


def shortest_path(
    graph: dict[str, list[tuple[str, float]]], start: str, end: str
) -> tuple[float | None, list[str]]:
    for edges in graph.values():
        for _, w in edges:
            if w < 0:
                raise ValueError("negative edge weight not allowed")
    dist: dict[str, float] = {start: 0.0}
    prev: dict[str, str | None] = {start: None}
    pq: list[tuple[float, str]] = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        if u == end:
            path = []
            cur: str | None = end
            while cur is not None:
                path.append(cur)
                cur = prev.get(cur)
            path.reverse()
            return (int(d) if d == int(d) else d), path
        for v, w in graph.get(u, []):
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return None, []
''',
    ),
    CodingTask(
        slug="ini",
        title="INI Configuration Parser",
        starter_py='''"""Lightweight INI parser supporting sections, comments, and quoted values."""


def parse_ini(text: str) -> dict[str, dict[str, str]]:
    """Parse INI text into {section_name: {key: value}}.

    - Keys before any [section] go into section 'DEFAULT'.
    - Blank lines and lines starting with '#' or ';' are ignored.
    - Values may be wrapped in matching single or double quotes (which are stripped).
    - Inline '#' or ';' comments outside quotes are stripped.
    - Leading/trailing whitespace around section names, keys, and unquoted values is trimmed.
    """
    result: dict[str, dict[str, str]] = {}
    section = "DEFAULT"
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]  # BUG: doesn't strip section name or create empty section dict
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            # BUG: does not ignore comments, strip inline comments, or unquote values
            result.setdefault(section, {})[k.strip()] = v.strip()
    return result
''',
        test_py='''import unittest
from solution import parse_ini


class TestIniParser(unittest.TestCase):
    def test_sections_comments_and_quotes(self):
        src = """
        # top comment
        env = prod ; inline comment
        [ server ]
        host = "127.0.0.1"
        note = 'keep # hash ; inside' # trailing comment
        port = 8080
        [empty]
        """
        parsed = parse_ini(src)
        self.assertEqual(parsed["DEFAULT"], {"env": "prod"})
        self.assertEqual(
            parsed["server"],
            {"host": "127.0.0.1", "note": "keep # hash ; inside", "port": "8080"},
        )
        self.assertIn("empty", parsed)
        self.assertEqual(parsed["empty"], {})

    def test_duplicate_key_overrides(self):
        parsed = parse_ini("[a]\\nx = 1\\nx = 2\\n")
        self.assertEqual(parsed["a"]["x"], "2")


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''def _clean_value(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    if s[0] in ('"', "'"):
        q = s[0]
        end = s.find(q, 1)
        if end != -1:
            return s[1:end]
    for i, ch in enumerate(s):
        if ch in ("#", ";"):
            return s[:i].strip()
    return s


def parse_ini(text: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    section = "DEFAULT"
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in ("#", ";"):
            continue
        if line.startswith("[") and "]" in line:
            section = line[1 : line.index("]")].strip()
            result.setdefault(section, {})
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            result.setdefault(section, {})[k.strip()] = _clean_value(v)
    return result
''',
    ),
    CodingTask(
        slug="expr",
        title="Arithmetic Expression Evaluator",
        starter_py='''"""Safe recursive-descent arithmetic expression evaluator (no eval/exec)."""


def evaluate(expr: str) -> float:
    """Evaluate arithmetic expression supporting + - * / // % **, unary +/-, and parentheses.

    Operator precedence (high to low):
      1. parentheses
      2. ** (right-associative; unary - binds looser than **, i.e. -2**2 == -4)
      3. unary +, -
      4. *, /, //, % (left-associative)
      5. +, - (left-associative)
    Raises ValueError on invalid syntax and ZeroDivisionError on division by zero.
    """
    # BUG: stub only parses a single float literal
    return float(expr.strip())
''',
        test_py='''import unittest
from solution import evaluate


class TestExpressionEvaluator(unittest.TestCase):
    def test_precedence_and_parens(self):
        self.assertAlmostEqual(evaluate("2 + 3 * 4"), 14.0)
        self.assertAlmostEqual(evaluate("(2 + 3) * 4"), 20.0)
        self.assertAlmostEqual(evaluate("20 - 6 - 4"), 10.0)
        self.assertAlmostEqual(evaluate("18 / 3 / 2"), 3.0)

    def test_power_and_unary(self):
        self.assertAlmostEqual(evaluate("2 ** 3 ** 2"), 512.0)
        self.assertAlmostEqual(evaluate("-2 ** 2"), -4.0)
        self.assertAlmostEqual(evaluate("(-2) ** 2"), 4.0)
        self.assertAlmostEqual(evaluate("--5 + +3"), 8.0)

    def test_floor_div_and_mod(self):
        self.assertAlmostEqual(evaluate("17 // 5 + 17 % 5"), 5.0)

    def test_errors(self):
        with self.assertRaises(ZeroDivisionError):
            evaluate("1 / (2 - 2)")
        with self.assertRaises(ValueError):
            evaluate("2 + * 3")


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''import re

_TOK_RE = re.compile(r"\\s*(?:(\\d+(?:\\.\\d+)?)|(\\*\\*|//|[+\\-*/%()])|(\\S))")


def evaluate(expr: str) -> float:
    tokens: list[str] = []
    for m in _TOK_RE.finditer(expr):
        if m.group(3):
            raise ValueError(f"unexpected character: {m.group(3)}")
        tokens.append(m.group(1) or m.group(2))
    pos = [0]

    def peek() -> str | None:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def consume() -> str:
        t = tokens[pos[0]]
        pos[0] += 1
        return t

    def parse_add() -> float:
        val = parse_mul()
        while peek() in ("+", "-"):
            op = consume()
            rhs = parse_mul()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_mul() -> float:
        val = parse_unary()
        while peek() in ("*", "/", "//", "%"):
            op = consume()
            rhs = parse_unary()
            if op == "*":
                val *= rhs
            elif op == "/":
                val /= rhs
            elif op == "//":
                val //= rhs
            else:
                val %= rhs
        return val

    def parse_unary() -> float:
        if peek() == "+":
            consume()
            return +parse_unary()
        if peek() == "-":
            consume()
            return -parse_unary()
        return parse_pow()

    def parse_pow() -> float:
        base = parse_primary()
        if peek() == "**":
            consume()
            exp = parse_unary()
            return base ** exp
        return base

    def parse_primary() -> float:
        t = peek()
        if t is None:
            raise ValueError("unexpected end of expression")
        if t == "(":
            consume()
            val = parse_add()
            if peek() != ")":
                raise ValueError("missing closing paren")
            consume()
            return val
        if t[0].isdigit():
            consume()
            return float(t)
        raise ValueError(f"unexpected token: {t}")

    res = parse_add()
    if peek() is not None:
        raise ValueError(f"trailing token: {peek()}")
    return res
''',
    ),
    CodingTask(
        slug="lcs",
        title="Diff / LCS Edit Script",
        starter_py='''"""Longest Common Subsequence and minimal diff edit script."""


def lcs(a: list, b: list) -> list:
    """Return a longest common subsequence of sequences a and b."""
    # BUG: greedy scan misses optimal LCS
    out = []
    j = 0
    for x in a:
        if j < len(b) and b[j] == x:
            out.append(x)
            j += 1
    return out


def unified_ops(a: list, b: list) -> list[tuple[str, object]]:
    """Return minimal edit script of ('=', x), ('-', x), ('+', x) transforming a into b.

    Keeping ('=' and '-') items in order must equal `a`, keeping ('=' and '+') items must equal `b`,
    and the count of ('=', x) ops must equal len(lcs(a, b)).
    """
    # BUG: emits all deletes then all inserts instead of using LCS
    return [("-", x) for x in a] + [("+", y) for y in b]
''',
        test_py='''import unittest
from solution import lcs, unified_ops


class TestDiffLcs(unittest.TestCase):
    def test_lcs_length_and_subsequence(self):
        a = list("ABCBDAB")
        b = list("BDCABA")
        sub = lcs(a, b)
        self.assertEqual(len(sub), 4)
        it_a, it_b = iter(a), iter(b)
        self.assertTrue(all(x in it_a for x in sub))
        self.assertTrue(all(x in it_b for x in sub))

    def test_unified_ops_minimal_and_exact(self):
        a = ["def f():", "  x = 1", "  return x"]
        b = ["def f():", "  x = 2", "  y = 3", "  return x"]
        ops = unified_ops(a, b)
        recon_a = [v for op, v in ops if op in ("=", "-")]
        recon_b = [v for op, v in ops if op in ("=", "+")]
        self.assertEqual(recon_a, a)
        self.assertEqual(recon_b, b)
        self.assertEqual(sum(1 for op, _ in ops if op == "="), 2)

    def test_empty_inputs(self):
        self.assertEqual(lcs([], [1, 2]), [])
        self.assertEqual(unified_ops([], [1, 2]), [("+", 1), ("+", 2)])
        self.assertEqual(unified_ops([1], []), [("-", 1)])


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''def _dp(a: list, b: list) -> list[list[int]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = 1 + dp[i + 1][j + 1]
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    return dp


def lcs(a: list, b: list) -> list:
    dp = _dp(a, b)
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return out


def unified_ops(a: list, b: list) -> list[tuple[str, object]]:
    dp = _dp(a, b)
    i = j = 0
    ops: list[tuple[str, object]] = []
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            ops.append(("=", a[i]))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            ops.append(("-", a[i]))
            i += 1
        else:
            ops.append(("+", b[j]))
            j += 1
    while i < len(a):
        ops.append(("-", a[i]))
        i += 1
    while j < len(b):
        ops.append(("+", b[j]))
        j += 1
    return ops
''',
    ),
    CodingTask(
        slug="semver",
        title="SemVer 2.0 Comparator",
        starter_py='''"""Semantic Versioning 2.0.0 parser, comparator, and sorter."""


def parse_semver(version: str) -> tuple[int, int, int, tuple[str, ...]]:
    """Parse 'MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]' into (major, minor, patch, prerelease_tuple).

    Build metadata after '+' is ignored for precedence. Raises ValueError on invalid semver.
    """
    # BUG: fails on prerelease and build metadata
    parts = version.split(".")
    if len(parts) != 3:
        raise ValueError("invalid semver")
    return int(parts[0]), int(parts[1]), int(parts[2]), ()


def compare_semver(a: str, b: str) -> int:
    """Return -1 if a < b, 0 if a == b, 1 if a > b per SemVer 2.0.0 rules.

    Key rules:
    - Release (no prerelease) > prerelease for same major.minor.patch.
    - Prerelease identifiers compare dot-by-dot: numeric < non-numeric; numeric compare as int;
      shorter prerelease tuple < longer if all preceding identifiers match.
    - Build metadata (+...) does not affect precedence.
    """
    pa, pb = parse_semver(a), parse_semver(b)
    return -1 if pa < pb else (1 if pa > pb else 0)


def sort_semver(versions: list[str]) -> list[str]:
    """Return versions sorted ascending by SemVer 2.0.0 precedence."""
    from functools import cmp_to_key
    return sorted(versions, key=cmp_to_key(compare_semver))
''',
        test_py='''import unittest
from solution import compare_semver, sort_semver


class TestSemVer(unittest.TestCase):
    def test_prerelease_and_build_precedence(self):
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
            "1.0.1",
            "1.10.0",
        ]
        self.assertEqual(sort_semver(list(reversed(ordered))), ordered)

    def test_build_metadata_ignored(self):
        self.assertEqual(compare_semver("1.2.3+build.1", "1.2.3+build.99"), 0)
        self.assertEqual(compare_semver("1.2.3-alpha+001", "1.2.3-alpha+exp"), 0)

    def test_invalid_raises(self):
        with self.assertRaises(ValueError):
            compare_semver("1.2", "1.2.0")


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''from functools import cmp_to_key
import re

_RE = re.compile(r"^(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?(?:\\+([0-9A-Za-z.-]+))?$")


def parse_semver(version: str) -> tuple[int, int, int, tuple[str, ...]]:
    m = _RE.match(version.strip())
    if not m:
        raise ValueError(f"invalid semver: {version}")
    pre = tuple(m.group(4).split(".")) if m.group(4) else ()
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), pre


def compare_semver(a: str, b: str) -> int:
    ma, mia, pa, prea = parse_semver(a)
    mb, mib, pb, preb = parse_semver(b)
    if (ma, mia, pa) != (mb, mib, pb):
        return -1 if (ma, mia, pa) < (mb, mib, pb) else 1
    if not prea and not preb:
        return 0
    if not prea:
        return 1
    if not preb:
        return -1
    for xa, xb in zip(prea, preb):
        if xa == xb:
            continue
        na, nb = xa.isdigit(), xb.isdigit()
        if na and nb:
            return -1 if int(xa) < int(xb) else 1
        if na != nb:
            return -1 if na else 1
        return -1 if xa < xb else 1
    if len(prea) == len(preb):
        return 0
    return -1 if len(prea) < len(preb) else 1


def sort_semver(versions: list[str]) -> list[str]:
    return sorted(versions, key=cmp_to_key(compare_semver))
''',
    ),
    CodingTask(
        slug="csv",
        title="RFC-4180 CSV Dialect Parser",
        starter_py='''"""RFC-4180 CSV parser implemented directly without importing stdlib csv."""


def parse_csv(text: str, delimiter: str = ",") -> list[list[str]]:
    """Parse CSV text into rows of field strings.

    Must handle:
    - Quoted fields containing delimiters, escaped quotes ('""' -> '"'), and embedded newlines.
    - Both LF ('\\n') and CRLF ('\\r\\n') row terminators.
    - Empty trailing fields (e.g. 'a,b,' -> ['a', 'b', '']).
    - Empty input -> [].
    """
    # BUG: naive split breaks on quoted delimiters, escaped quotes, and multiline fields
    if not text:
        return []
    return [line.split(delimiter) for line in text.splitlines()]
''',
        test_py='''import unittest
from solution import parse_csv


class TestCsvParser(unittest.TestCase):
    def test_quoted_delimiters_and_escaped_quotes(self):
        src = 'name,note\\n"Ada, L.","She said ""hello"""\\n'
        self.assertEqual(parse_csv(src), [["name", "note"], ["Ada, L.", 'She said "hello"']])

    def test_embedded_newlines_and_crlf(self):
        src = 'a,b\\r\\n"line1\\nline2",42\\r\\n'
        self.assertEqual(parse_csv(src), [["a", "b"], ["line1\\nline2", "42"]])

    def test_empty_fields_and_custom_delimiter(self):
        self.assertEqual(parse_csv("a;;c;\\n", delimiter=";"), [["a", "", "c", ""]])
        self.assertEqual(parse_csv(""), [])


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''def parse_csv(text: str, delimiter: str = ",") -> list[list[str]]:
    if not text:
        return []
    rows: list[list[str]] = []
    row: list[str] = []
    field: list[str] = []
    in_quotes = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    field.append('"')
                    i += 2
                    continue
                in_quotes = False
                i += 1
                continue
            field.append(ch)
            i += 1
        else:
            if ch == '"' and not field:
                in_quotes = True
                i += 1
            elif ch == delimiter:
                row.append("".join(field))
                field = []
                i += 1
            elif ch == "\\r" and i + 1 < n and text[i + 1] == "\\n":
                row.append("".join(field))
                rows.append(row)
                row = []
                field = []
                i += 2
            elif ch in ("\\n", "\\r"):
                row.append("".join(field))
                rows.append(row)
                row = []
                field = []
                i += 1
            else:
                field.append(ch)
                i += 1
    if field or row:
        row.append("".join(field))
        rows.append(row)
    return rows
''',
    ),
    CodingTask(
        slug="hashring",
        title="Consistent Hash Ring",
        starter_py='''"""Consistent hash ring with virtual nodes."""
import hashlib


class HashRing:
    def __init__(self, nodes: list[str] | None = None, replicas: int = 64):
        if replicas <= 0:
            raise ValueError("replicas must be positive")
        self.replicas = replicas
        self._nodes: list[str] = []
        for n in nodes or []:
            self.add_node(n)

    def add_node(self, node: str) -> None:
        if node not in self._nodes:
            self._nodes.append(node)

    def remove_node(self, node: str) -> None:
        if node in self._nodes:
            self._nodes.remove(node)

    def get_node(self, key: str) -> str | None:
        """Map key deterministically to a node on the ring (None if ring is empty)."""
        # BUG: uses modulo len(nodes) which remaps almost every key when a node is added/removed
        if not self._nodes:
            return None
        h = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16)
        return self._nodes[h % len(self._nodes)]
''',
        test_py='''import unittest
from solution import HashRing


class TestHashRing(unittest.TestCase):
    def test_empty_and_deterministic(self):
        empty = HashRing()
        self.assertIsNone(empty.get_node("k1"))
        ring = HashRing(["n1", "n2", "n3"], replicas=64)
        first = ring.get_node("user:42")
        self.assertIn(first, {"n1", "n2", "n3"})
        self.assertEqual(ring.get_node("user:42"), first)

    def test_minimal_key_movement_on_add_and_remove(self):
        ring = HashRing(["n1", "n2", "n3", "n4"], replicas=100)
        keys = [f"key-{i}" for i in range(400)]
        before = {k: ring.get_node(k) for k in keys}
        ring.add_node("n5")
        moved_add = sum(1 for k in keys if ring.get_node(k) != before[k])
        # Ideal is ~20% (80 keys); modulo remaps ~80% (320 keys)
        self.assertLess(moved_add, 160)
        self.assertGreater(moved_add, 20)

        ring.remove_node("n5")
        for k in keys:
            self.assertEqual(ring.get_node(k), before[k])


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''import bisect
import hashlib


class HashRing:
    def __init__(self, nodes: list[str] | None = None, replicas: int = 64):
        if replicas <= 0:
            raise ValueError("replicas must be positive")
        self.replicas = replicas
        self._nodes: set[str] = set()
        self._ring: dict[int, str] = {}
        self._sorted_keys: list[int] = []
        for n in nodes or []:
            self.add_node(n)

    @staticmethod
    def _hash(s: str) -> int:
        return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)

    def add_node(self, node: str) -> None:
        if node in self._nodes:
            return
        self._nodes.add(node)
        for i in range(self.replicas):
            h = self._hash(f"{node}#{i}")
            self._ring[h] = node
            bisect.insort(self._sorted_keys, h)

    def remove_node(self, node: str) -> None:
        if node not in self._nodes:
            return
        self._nodes.remove(node)
        for i in range(self.replicas):
            h = self._hash(f"{node}#{i}")
            if self._ring.get(h) == node:
                del self._ring[h]
                idx = bisect.bisect_left(self._sorted_keys, h)
                if idx < len(self._sorted_keys) and self._sorted_keys[idx] == h:
                    self._sorted_keys.pop(idx)

    def get_node(self, key: str) -> str | None:
        if not self._sorted_keys:
            return None
        h = self._hash(key)
        idx = bisect.bisect_left(self._sorted_keys, h)
        if idx == len(self._sorted_keys):
            idx = 0
        return self._ring[self._sorted_keys[idx]]
''',
    ),
    CodingTask(
        slug="pct",
        title="Sliding-Window Percentile Tracker",
        starter_py='''"""Fixed-size sliding-window percentile and mean tracker."""


class WindowPercentile:
    def __init__(self, window_size: int):
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._values: list[float] = []

    def add(self, value: float) -> None:
        """Append value, evicting oldest if window exceeds window_size."""
        # BUG: never evicts values older than window_size
        self._values.append(float(value))

    @property
    def count(self) -> int:
        return len(self._values)

    def mean(self) -> float:
        if not self._values:
            raise ValueError("no samples")
        return sum(self._values) / len(self._values)

    def percentile(self, p: float) -> float:
        """Return p-th percentile (0 <= p <= 100) using linear interpolation on sorted window.

        Index pos = (p / 100.0) * (n - 1); interpolate between floor(pos) and ceil(pos).
        Raises ValueError if empty or p outside [0, 100].
        """
        # BUG: does not validate p, does not interpolate
        if not self._values:
            raise ValueError("no samples")
        s = sorted(self._values)
        return s[int((p / 100.0) * (len(s) - 1))]
''',
        test_py='''import unittest
from solution import WindowPercentile


class TestWindowPercentile(unittest.TestCase):
    def test_sliding_eviction_and_mean(self):
        w = WindowPercentile(4)
        for v in [100, 10, 20, 30, 40]:
            w.add(v)
        self.assertEqual(w.count, 4)
        self.assertAlmostEqual(w.mean(), 25.0)
        self.assertAlmostEqual(w.percentile(50), 25.0)
        self.assertAlmostEqual(w.percentile(0), 10.0)
        self.assertAlmostEqual(w.percentile(100), 40.0)

    def test_linear_interpolation(self):
        w = WindowPercentile(5)
        for v in [40, 10, 50, 20, 30]:
            w.add(v)
        self.assertAlmostEqual(w.percentile(25), 20.0)
        self.assertAlmostEqual(w.percentile(90), 46.0)
        self.assertAlmostEqual(w.percentile(12.5), 15.0)

    def test_validation(self):
        w = WindowPercentile(3)
        with self.assertRaises(ValueError):
            w.percentile(50)
        w.add(5.0)
        with self.assertRaises(ValueError):
            w.percentile(-1)
        with self.assertRaises(ValueError):
            w.percentile(101)


if __name__ == "__main__":
    unittest.main()
''',
        mock_fix_py='''from collections import deque
import math


class WindowPercentile:
    def __init__(self, window_size: int):
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._values: deque[float] = deque(maxlen=window_size)

    def add(self, value: float) -> None:
        self._values.append(float(value))

    @property
    def count(self) -> int:
        return len(self._values)

    def mean(self) -> float:
        if not self._values:
            raise ValueError("no samples")
        return sum(self._values) / len(self._values)

    def percentile(self, p: float) -> float:
        if not self._values:
            raise ValueError("no samples")
        if p < 0.0 or p > 100.0:
            raise ValueError("percentile must be in [0, 100]")
        s = sorted(self._values)
        pos = (p / 100.0) * (len(s) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return s[lo]
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)
''',
    ),
)

AGENT_PROMPT_TEMPLATE = (
    "Inspect solution.py and test_task.py, fix all bugs in solution.py so "
    "`python3 -m unittest test_task.py` passes completely, run "
    "`python3 -m unittest test_task.py` with bash to verify it passes, "
    "and reply with a one-sentence summary of your fix. Do not modify test_task.py."
)


# ============================================================================
# Process Lifecycle, Networking & Server Helpers
# ============================================================================

_MANAGED_PROCS: list[subprocess.Popen[Any]] = []
_MANAGED_DIRS: list[Path] = []
_CLEANUP_LOCK = threading.Lock()


def _register_proc(proc: subprocess.Popen[Any]) -> None:
    with _CLEANUP_LOCK:
        _MANAGED_PROCS.append(proc)


def _unregister_proc(proc: subprocess.Popen[Any]) -> None:
    with _CLEANUP_LOCK:
        try:
            _MANAGED_PROCS.remove(proc)
        except ValueError:
            pass


def _terminate_proc(proc: subprocess.Popen[Any], timeout_s: float = 15.0) -> int:
    if proc.poll() is not None:
        return int(proc.returncode)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        return int(proc.wait(timeout=timeout_s))
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            return int(proc.wait(timeout=5.0))
        except Exception:
            return -9


def _rmtree_force(path: Path) -> None:
    """Remove a directory tree even when Vibe creates read-only plugin cache subdirs."""
    if not path.exists():
        return
    for root, dirs, files in os.walk(path, topdown=True, followlinks=False):
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        for name in dirs:
            try:
                os.chmod(os.path.join(root, name), 0o700)
            except OSError:
                pass
        for name in files:
            try:
                os.chmod(os.path.join(root, name), 0o600)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def cleanup_all() -> None:
    with _CLEANUP_LOCK:
        procs = list(reversed(_MANAGED_PROCS))
        dirs = list(_MANAGED_DIRS)
        _MANAGED_PROCS.clear()
        _MANAGED_DIRS.clear()
    for p in procs:
        _terminate_proc(p, timeout_s=10.0)
    for d in dirs:
        _rmtree_force(d)


atexit.register(cleanup_all)


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def http_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_vibe_config_toml(
    *,
    api_base: str,
    model_name: str,
    alias: str = "sparkles-m5-nano",
) -> str:
    return (
        f'active_model = "{alias}"\n'
        "enable_telemetry = false\n"
        "enable_update_checks = false\n"
        "enable_model_catalog = false\n"
        "enable_builtin_models = false\n"
        "enable_connectors = false\n"
        "enable_mcp = false\n"
        "enable_pr_monitoring = false\n"
        "enable_notifications = false\n"
        "enable_subagents = false\n"
        "enable_auto_approve = true\n"
        'default_approval_policy = "auto-approve"\n'
        "include_project_context = false\n"
        "\n"
        "[experiments]\n"
        "enable = false\n"
        "\n"
        "[utility_models]\n"
        'title = ""\n'
        'smart_approve = ""\n'
        'prompt_suggestion = ""\n'
        "\n"
        "[[providers]]\n"
        'name = "sparkles"\n'
        f'api_base = "{api_base}"\n'
        'api_key_env_var = ""\n'
        'api_style = "openai"\n'
        'backend = "generic"\n'
        'reasoning_field_name = "reasoning_content"\n'
        "emits_finish_reason = true\n"
        "\n"
        "[[models]]\n"
        f'name = "{model_name}"\n'
        'provider = "sparkles"\n'
        f'alias = "{alias}"\n'
        'display_name = "Mistral 5 Nano (Sparkles GB10)"\n'
        "temperature = 0.0\n"
        'thinking_levels = ["low", "high", "max"]\n'
        "max_context_length = 262144\n"
        "input_price = 0.0\n"
        "output_price = 0.0\n"
    )


def detect_vibe_version(vibe_bin: str) -> str:
    try:
        p = subprocess.run(
            [vibe_bin, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5.0,
            check=False,
        )
        out = (p.stdout or "").strip().splitlines()
        return out[0].strip() if out else "vibe"
    except Exception:
        return "vibe"


def launch_sparkles_server(
    *,
    server_bin: Path,
    model_path: Path,
    host: str,
    port: int,
    extra_args: list[str],
    log_path: Path,
    ready_timeout_s: float = 240.0,
) -> tuple[subprocess.Popen[Any], str, dict[str, Any]]:
    actual_port = port if port > 0 else pick_free_port(host)
    base_url = f"http://{host}:{actual_port}"
    cmd = [
        str(server_bin),
        "--arch", "m5",
        "--model", str(model_path),
        "--host", host,
        "--port", str(actual_port),
        *extra_args,
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    log_fh.close()
    _register_proc(proc)

    t0 = time.monotonic()
    last_err = ""
    while time.monotonic() - t0 < ready_timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"sparkles_server exited early (rc={proc.returncode}):\n{tail}")
        try:
            health = http_json(f"{base_url}/health", timeout=2.5)
            if health.get("status") == "ok":
                return proc, base_url, health
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.35)

    _terminate_proc(proc)
    raise RuntimeError(f"sparkles_server did not become healthy within {ready_timeout_s:.0f}s ({last_err})")


def run_silent_warmup(base_url: str, model_name: str) -> dict[str, Any]:
    """Run one tiny warmup chat completion and return post-warmup /health snapshot."""
    http_json(
        f"{base_url}/v1/chat/completions",
        payload={
            "model": model_name,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "reasoning_effort": "low",
        },
        timeout=60.0,
    )
    return http_json(f"{base_url}/health", timeout=5.0)


# ============================================================================
# Live Server Telemetry Sampler (~5 Hz)
# ============================================================================

class WaveTelemetryPoller:
    """Polls `sparkles_server` `/stats` at ~5 Hz during a wave and drives live board updates."""

    def __init__(
        self,
        *,
        base_url: str | None,
        board: BoardEmitter,
        board_title: str,
        wave_n: int,
        wave_idx: int,
        total_waves: int,
        all_waves: list[int],
        wave_results: dict[int, dict[str, Any]],
        baseline_peak_tps: float | None,
        done_agents_before_wave: int,
        total_agents_all_waves: int,
        poll_interval_s: float = 0.20,
        mock: bool = False,
    ) -> None:
        self.base_url = base_url
        self.board = board
        self.board_title = board_title
        self.wave_n = wave_n
        self.wave_idx = wave_idx
        self.total_waves = total_waves
        self.all_waves = all_waves
        self.wave_results = wave_results
        self.baseline_peak_tps = baseline_peak_tps
        self.done_agents_before_wave = done_agents_before_wave
        self.total_agents_all_waves = total_agents_all_waves
        self.poll_interval_s = poll_interval_s
        self.mock = mock

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

        self.start_stats: dict[str, Any] = {}
        self.last_stats: dict[str, Any] = {}
        self.samples: deque[tuple[float, int]] = deque(maxlen=64)
        self.live_agg_tps: float = 0.0
        self.peak_agg_tps: float = 0.0
        self.active_decode_s: float = 0.0
        self.max_active_slots: int = 0
        self.max_decoding_slots: int = 0
        self.max_kv_pages_used: int = 0
        self.kv_pages_total: int = 0
        self.max_uma_gib: float = 0.0
        self.poll_errors: int = 0

        # Live agent counters updated by worker threads
        self.agents_done: int = 0
        self.tests_pass: int = 0
        self.tool_calls: int = 0
        self.mock_decode_tokens: int = 0
        self.mock_prefill_tokens: int = 0
        self.mock_cached_tokens: int = 0
        self._last_board_emit: float = 0.0
        self._prev_t: float = 0.0

    def note_tool_call(self) -> None:
        with self._lock:
            self.tool_calls += 1

    def note_agent_done(self, passed: bool, mock_tokens: int = 0) -> None:
        with self._lock:
            self.agents_done += 1
            if passed:
                self.tests_pass += 1
            if self.mock:
                self.mock_prefill_tokens += 420
                self.mock_cached_tokens += 3800

    def _fetch_stats(self) -> dict[str, Any]:
        if self.mock or not self.base_url:
            with self._lock:
                active = max(0, self.wave_n - self.agents_done)
                # Realistic synthetic scaling curve for pure-CPU --mock mode
                sim_tps = 0.0 if active == 0 else min(580.0, 96.0 * (active ** 0.68))
                dt = max(0.0, time.monotonic() - (self._prev_t or time.monotonic()))
                self.mock_decode_tokens += int(round(sim_tps * dt))
                return {
                    "status": "ok",
                    "active_slots": active,
                    "decoding_slots": active,
                    "prefilling_slots": 0,
                    "waiting_requests": 0,
                    "kv_pages_used": 64 + active * 24,
                    "kv_pages_total": 4096,
                    "total_decode_tokens": self.mock_decode_tokens,
                    "total_prefill_tokens": self.mock_prefill_tokens,
                    "total_cached_tokens": self.mock_cached_tokens,
                    "spec_drafted_tokens": max(1, int(self.mock_decode_tokens * 0.85)),
                    "spec_accepted_tokens": int(self.mock_decode_tokens * 0.62),
                    "lazy_graph_captures": 0,
                }
        return http_json(f"{self.base_url}/stats", timeout=2.0)

    def start(self) -> None:
        now = time.monotonic()
        self._prev_t = now
        try:
            self.start_stats = self._fetch_stats()
            self.last_stats = dict(self.start_stats)
            self.kv_pages_total = int(self.start_stats.get("kv_pages_total") or 0)
            self.samples.append((now, int(self.start_stats.get("total_decode_tokens") or 0)))
        except Exception:
            self.poll_errors += 1
        self._thread = threading.Thread(target=self._run, name=f"stats-poller-{self.wave_n}x", daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        try:
            self.last_stats = self._fetch_stats()
        except Exception:
            self.poll_errors += 1
        return self.snapshot_summary()

    def _compute_wave_deltas(self, st: dict[str, Any]) -> dict[str, float]:
        d_dec = max(0, int(st.get("total_decode_tokens") or 0) - int(self.start_stats.get("total_decode_tokens") or 0))
        d_pre = max(0, int(st.get("total_prefill_tokens") or 0) - int(self.start_stats.get("total_prefill_tokens") or 0))
        d_cac = max(0, int(st.get("total_cached_tokens") or 0) - int(self.start_stats.get("total_cached_tokens") or 0))
        d_drf = max(0, int(st.get("spec_drafted_tokens") or 0) - int(self.start_stats.get("spec_drafted_tokens") or 0))
        d_acc = max(0, int(st.get("spec_accepted_tokens") or 0) - int(self.start_stats.get("spec_accepted_tokens") or 0))
        cache_pct = (100.0 * d_cac / (d_cac + d_pre)) if (d_cac + d_pre) > 0 else 0.0
        spec_pct = (100.0 * d_acc / d_drf) if d_drf > 0 else 0.0
        return {
            "decode_tokens": float(d_dec),
            "prefill_tokens": float(d_pre),
            "cached_tokens": float(d_cac),
            "spec_drafted": float(d_drf),
            "spec_accepted": float(d_acc),
            "cache_pct": cache_pct,
            "spec_pct": spec_pct,
        }

    def _emit_live_board(self, st: dict[str, Any]) -> None:
        with self._lock:
            done_n = self.agents_done
            pass_n = self.tests_pass
            tools_n = self.tool_calls
            live_tps = self.live_agg_tps
            peak_tps = self.peak_agg_tps
        deltas = self._compute_wave_deltas(st)
        base_peak = self.baseline_peak_tps if (self.baseline_peak_tps and self.baseline_peak_tps > 0) else max(peak_tps, 1e-6)
        scale = (peak_tps / base_peak) if peak_tps > 0 else 0.0

        active_slots = int(st.get("active_slots") or 0)
        dec_slots = int(st.get("decoding_slots") or 0)
        pre_slots = int(st.get("prefilling_slots") or 0)
        kv_used = int(st.get("kv_pages_used") or 0)
        kv_tot = int(st.get("kv_pages_total") or 0)

        self.board.emit_header(
            title=self.board_title,
            state="RUNNING",
            done=self.done_agents_before_wave + done_n,
            total=self.total_agents_all_waves,
            spark=live_tps,
            kpis=[
                {"label": "wave", "value": f"{self.wave_n}x", "color": "cyan"},
                {"label": "agents", "value": f"{done_n}/{self.wave_n}", "color": "gold"},
                {"label": "agg", "value": f"{live_tps:.0f}t/s", "color": "green"},
                {"label": "peak", "value": f"{peak_tps:.0f}t/s", "color": "gold"},
                {"label": "cache", "value": f"{deltas['cache_pct']:.1f}%", "color": "purple"},
                {"label": "spec", "value": f"{deltas['spec_pct']:.0f}%", "color": "cyan"},
            ],
            subtitle=(
                f"Wave {self.wave_idx + 1}/{self.total_waves} ({self.wave_n}x Vibe) · "
                f"slots {dec_slots}d/{pre_slots}p ({active_slots} act) · "
                f"KV {kv_used}/{kv_tot}p · tools {tools_n} · pass {pass_n}/{self.wave_n}"
            ),
        )
        self.board.emit_row(
            f"wave_{self.wave_n}",
            f"{self.wave_n}x Vibe",
            done=done_n,
            total=self.wave_n,
            metrics={
                "ok": f"{pass_n}/{self.wave_n}",
                "tools": str(tools_n),
                "agg": f"{peak_tps:.0f}t/s" if peak_tps > 0 else "--",
                "scale": f"{scale:.2f}x" if peak_tps > 0 else "--",
            },
            badge="RUN",
            highlight=True,
        )

        # Update scaling bar chart live
        bar_items = []
        max_bar = max(100.0, peak_tps)
        for wn in self.all_waves:
            if wn == self.wave_n:
                val = peak_tps
                sc = (val / base_peak) if (val > 0 and base_peak > 0) else 0.0
                bar_items.append({
                    "key": f"wave_{wn}",
                    "label": f"{wn}x Vibe",
                    "value": round(val, 1),
                    "color": "gold",
                    "tag": f"{sc:.2f}x" if val > 0 else "RUN",
                })
            elif wn in self.wave_results:
                wr = self.wave_results[wn]
                val = float(wr.get("peak_agg_tps") or 0.0)
                sc = float(wr.get("scale_vs_1x") or 0.0)
                max_bar = max(max_bar, val)
                bar_items.append({
                    "key": f"wave_{wn}",
                    "label": f"{wn}x Vibe",
                    "value": round(val, 1),
                    "color": "green" if wr.get("all_passed") else "amber",
                    "tag": f"{sc:.2f}x",
                })
            else:
                bar_items.append({
                    "key": f"wave_{wn}",
                    "label": f"{wn}x Vibe",
                    "value": 0.0,
                    "color": "muted",
                    "tag": "PEND",
                })
        self.board.emit_bars(
            bar_items,
            max_value=max(100.0, max_bar * 1.12),
            unit=" t/s",
            subtitle="Peak Server Aggregate Decode Throughput (tok/s)",
        )

    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            try:
                st = self._fetch_stats()
                self.last_stats = st
                dec_tot = int(st.get("total_decode_tokens") or 0)
                dt_step = max(0.0, now - self._prev_t)
                self._prev_t = now
                if int(st.get("decoding_slots") or 0) > 0:
                    self.active_decode_s += dt_step
                self.max_active_slots = max(self.max_active_slots, int(st.get("active_slots") or 0))
                self.max_decoding_slots = max(self.max_decoding_slots, int(st.get("decoding_slots") or 0))
                self.max_kv_pages_used = max(self.max_kv_pages_used, int(st.get("kv_pages_used") or 0))
                if st.get("kv_pages_total"):
                    self.kv_pages_total = int(st["kv_pages_total"])

                self.samples.append((now, dec_tot))
                # Rolling ~0.8s window for smooth live agg tok/s
                live_tps = 0.0
                for ts_old, tok_old in reversed(self.samples):
                    span = now - ts_old
                    if span >= 0.75:
                        live_tps = max(0.0, (dec_tot - tok_old) / span)
                        break
                else:
                    if len(self.samples) >= 2:
                        ts0, tok0 = self.samples[0]
                        span = now - ts0
                        if span >= 0.25:
                            live_tps = max(0.0, (dec_tot - tok0) / span)

                # Sustained >= 0.8s rolling window for honest non-spiky peak agg tok/s
                sustained_tps = 0.0
                for ts_old, tok_old in reversed(self.samples):
                    span = now - ts_old
                    if span >= 0.80:
                        sustained_tps = max(0.0, (dec_tot - tok_old) / span)
                        break

                with self._lock:
                    self.live_agg_tps = live_tps
                    if sustained_tps > self.peak_agg_tps:
                        self.peak_agg_tps = sustained_tps

                hw = poll_gb10_telemetry(query_gpu=False)
                self.max_uma_gib = max(self.max_uma_gib, float(hw.get("uma_used_gib") or 0.0))

                if now - self._last_board_emit >= 0.35:
                    self._emit_live_board(st)
                    self._last_board_emit = now
            except Exception:
                self.poll_errors += 1
            self._stop.wait(self.poll_interval_s)

    def snapshot_summary(self) -> dict[str, Any]:
        deltas = self._compute_wave_deltas(self.last_stats or self.start_stats)
        dec_tok = deltas["decode_tokens"]
        active_tps = (dec_tok / self.active_decode_s) if self.active_decode_s >= 0.25 else 0.0
        peak_tps = max(self.peak_agg_tps, active_tps)
        return {
            "decode_tokens": int(dec_tok),
            "prefill_tokens": int(deltas["prefill_tokens"]),
            "cached_tokens": int(deltas["cached_tokens"]),
            "prefix_cache_pct": round(deltas["cache_pct"], 2),
            "spec_drafted": int(deltas["spec_drafted"]),
            "spec_accepted": int(deltas["spec_accepted"]),
            "spec_accept_pct": round(deltas["spec_pct"], 2),
            "active_decode_s": round(self.active_decode_s, 2),
            "avg_active_agg_tps": round(active_tps, 1),
            "peak_agg_tps": round(peak_tps, 1),
            "max_active_slots": self.max_active_slots,
            "max_decoding_slots": self.max_decoding_slots,
            "max_kv_pages_used": self.max_kv_pages_used,
            "kv_pages_total": self.kv_pages_total,
            "max_uma_gib": round(self.max_uma_gib, 2),
            "lazy_graph_captures": int((self.last_stats or {}).get("lazy_graph_captures") or 0),
            "poll_errors": self.poll_errors,
        }


# ============================================================================
# Custom Split Layout, Command Sanitization & Parallel Agent Lane Coordinator
# ============================================================================

NUM_AGENT_LANES = 4

_TMP_CD_PREFIX_RE = re.compile(r"^\s*cd\s+(?:'[^']*'|\"[^\"]*\"|\S+)\s*(?:&&|;)\s*")
_TMP_TRUNCATED_CD_RE = re.compile(r"^\s*cd\s+/tmp/sparkles-m5-vibe-demo-\S*(?:\.{3})?\s*$")
_TMP_SANDBOX_DIR_RE = re.compile(r"/tmp/sparkles-m5-vibe-demo-[A-Za-z0-9_.-]+(?:/[^\s'\"`]+)*/")
_TMP_SANDBOX_ANY_RE = re.compile(r"/tmp/sparkles-m5-vibe-demo-[A-Za-z0-9_.-]+\S*")


def build_demo_layout(board_title: str) -> LayoutNode:
    """Build the bespoke Left-Condensed (36%) + Right 2x2 Live Agents Grid (64%) layout."""
    return V(
        Pane("header", board_title, "telemetry_bar"),
        H(
            # Left split (~36% width): ALL condensed metrics, scaling chart, and compact log
            V(
                Pane("scores", "Concurrency Waves", "scoreboard"),
                V(
                    Pane("bars", "Aggregate Throughput (tok/s)", "bar_chart"),
                    Pane("log", "Event Log", "stream_pane"),
                    ratio=0.45,
                ),
                ratio=0.34,
            ),
            # Right split (~64% width): 2x2 LIVE CODING AGENTS GRID
            Grid(
                2,
                2,
                [
                    Pane("agent_0", "Agent Lane 1", "stream_pane"),
                    Pane("agent_1", "Agent Lane 2", "stream_pane"),
                    Pane("agent_2", "Agent Lane 3", "stream_pane"),
                    Pane("agent_3", "Agent Lane 4", "stream_pane"),
                ],
            ),
            ratio=0.36,
        ),
        ratio=0.11,
    )


def format_board_title(server_version: str, waves: list[int]) -> str:
    wave_span = f"{waves[0]}x→{waves[-1]}x"
    return f"Sparkles {server_version} · Mistral 5 Nano · Vibe Coding Agents ({wave_span})"


def clean_bash_command(cmd: str) -> str:
    """Strip ephemeral sandbox `cd /tmp/sparkles-m5-vibe-demo-... &&` clutter from bash commands."""
    s = " ".join((cmd or "").replace("\r", " ").replace("\n", " ").split())
    if not s:
        return "bash"
    if _TMP_TRUNCATED_CD_RE.match(s):
        return "python3 -m unittest test_task.py"
    s = _TMP_CD_PREFIX_RE.sub("", s)
    s = _TMP_SANDBOX_DIR_RE.sub("", s)
    s = _TMP_SANDBOX_ANY_RE.sub(".", s)
    s = s.strip()
    return s or "python3 -m unittest test_task.py"


class LaneTracker:
    """Thread-safe coordinator mapping wave agents onto the 4 right-split live agent panes."""

    def __init__(self, board: BoardEmitter, wave_n: int, wave_tasks: list[CodingTask], all_waves: list[int]) -> None:
        self.board = board
        self.wave_n = wave_n
        self._lock = threading.Lock()
        self.lane_assigned: dict[int, list[tuple[int, str, str]]] = {i: [] for i in range(NUM_AGENT_LANES)}
        self.lane_done: dict[int, set[int]] = {i: set() for i in range(NUM_AGENT_LANES)}
        self.lane_failed: dict[int, set[int]] = {i: set() for i in range(NUM_AGENT_LANES)}
        for idx, task in enumerate(wave_tasks):
            self.lane_assigned[idx % NUM_AGENT_LANES].append((idx, task.slug, task.title))

        # Initialize each of the 4 right-split agent panes cleanly for this wave
        for lane in range(NUM_AGENT_LANES):
            pane = f"agent_{lane}"
            assigned = self.lane_assigned[lane]
            if not assigned:
                next_wave = next((w for w in all_waves if w > lane), None)
                wait_msg = f"Waiting for {next_wave}× wave..." if next_wave else "Idle"
                self.board.emit_stream(
                    f"{wait_msg}\n",
                    pane=pane,
                    kind="text",
                    state="IDLE",
                    subtitle=wait_msg,
                    clear=True,
                )
            elif len(assigned) == 1:
                idx0, slug0, title0 = assigned[0]
                sub = f"[Wave {wave_n}×] vibe-{idx0 + 1}/{slug0} · starting"
                self.board.emit_stream(
                    f"▶ vibe-{idx0 + 1}/{slug0}: {title0}\n",
                    pane=pane,
                    kind="label",
                    state="RUN",
                    subtitle=sub,
                    clear=True,
                )
            else:
                slugs = ", ".join(f"vibe-{i + 1}/{sl}" for i, sl, _ in assigned)
                sub = f"[Wave {wave_n}×] {len(assigned)} parallel agents · starting"
                self.board.emit_stream(
                    f"▶ Wave {wave_n}× lane {lane + 1}: {slugs}\n",
                    pane=pane,
                    kind="label",
                    state="RUN",
                    subtitle=sub,
                    clear=True,
                )

    def _prefix(self, agent_idx: int, slug: str) -> str:
        return "" if self.wave_n <= NUM_AGENT_LANES else f"[vibe-{agent_idx + 1}/{slug}] "

    def emit_step(
        self,
        *,
        agent_idx: int,
        slug: str,
        text: str,
        kind: str,
        turns: int,
        tool_calls: int,
    ) -> None:
        lane = agent_idx % NUM_AGENT_LANES
        pane = f"agent_{lane}"
        sub = f"[Wave {self.wave_n}×] vibe-{agent_idx + 1}/{slug} · {turns}t · {tool_calls} tools"
        pref = self._prefix(agent_idx, slug)
        self.board.emit_stream(
            f"{pref}{text}",
            pane=pane,
            kind=kind,
            state="RUN",
            subtitle=sub,
        )

    def finish_agent(
        self,
        *,
        agent_idx: int,
        slug: str,
        passed: bool,
        elapsed_s: float,
        turns: int,
        tool_calls: int,
        rc: int,
        verify_msg: str,
    ) -> None:
        lane = agent_idx % NUM_AGENT_LANES
        pane = f"agent_{lane}"
        with self._lock:
            self.lane_done[lane].add(agent_idx)
            if not passed:
                self.lane_failed[lane].add(agent_idx)
            assigned_cnt = len(self.lane_assigned[lane])
            done_cnt = len(self.lane_done[lane])
            has_fail = bool(self.lane_failed[lane])
        if done_cnt >= assigned_cnt:
            lane_state = "ERR" if has_fail else "PASS"
        else:
            lane_state = "RUN"

        status_word = "PASS" if passed else "FAIL"
        sub = f"[Wave {self.wave_n}×] vibe-{agent_idx + 1}/{slug} · {turns}t · {tool_calls} tools · {status_word}"
        pref = self._prefix(agent_idx, slug)
        if passed:
            self.board.emit_stream(
                f"{pref}✓ unittest PASS ({elapsed_s:.1f}s, {turns}t, {tool_calls} tools)\n",
                pane=pane,
                kind="ok",
                state=lane_state,
                subtitle=sub,
            )
            self.board.emit_stream(
                f"✓ vibe-{agent_idx + 1}/{slug} PASS ({elapsed_s:.1f}s)\n",
                pane="log",
                kind="ok",
            )
        else:
            self.board.emit_stream(
                f"{pref}✗ unittest FAIL ({elapsed_s:.1f}s, rc={rc}): {verify_msg}\n",
                pane=pane,
                kind="err",
                state=lane_state,
                subtitle=sub,
            )
            self.board.emit_stream(
                f"✗ vibe-{agent_idx + 1}/{slug} FAIL ({elapsed_s:.1f}s): {verify_msg}\n",
                pane="log",
                kind="err",
            )


# ============================================================================
# Vibe Streaming Event Parser & Single-Agent Execution
# ============================================================================

def _compact_one_line(text: str, max_len: int = 86) -> str:
    flat = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    if len(flat) <= max_len:
        return flat
    return flat[: max_len - 3].rstrip() + "..."


def _summarize_tool_effect(ev: dict[str, Any]) -> tuple[str, bool | None]:
    detail = ev.get("detail") or {}
    state = ev.get("state") or {}
    tool_raw = str(detail.get("toolName") or ev.get("title") or "tool")
    tool_short = tool_raw.split(".")[-1]
    disp = detail.get("display") or {}
    inp = detail.get("input") or {}

    desc = ""
    if tool_short == "bash":
        cmd = str(inp.get("command") or disp.get("message") or disp.get("summary") or "")
        desc = f"bash: {_compact_one_line(clean_bash_command(cmd), 64)}"
    elif tool_short in ("edit", "write_file", "read_file"):
        fp = str(inp.get("filePath") or inp.get("path") or disp.get("message") or "solution.py")
        desc = f"{tool_short} {Path(fp).name}"
    else:
        summary = str(disp.get("summary") or disp.get("message") or tool_short)
        desc = _compact_one_line(summary, 64)

    status = str(state.get("status") or "").lower()
    st_disp = state.get("display") or {}
    success = st_disp.get("success")
    if success is None and status:
        success = status == "completed"
    return desc, success


def run_unittest_verify(work_dir: Path, expected_test_sha: str) -> tuple[bool, str]:
    test_path = work_dir / "test_task.py"
    if not test_path.is_file():
        return False, "test_task.py missing"
    if sha256_file(test_path) != expected_test_sha:
        return False, "test_task.py was modified"
    try:
        py_bin = sys.executable or shutil.which("python3") or "/usr/bin/python3"
        p = subprocess.run(
            [py_bin, "-m", "unittest", "test_task.py"],
            cwd=str(work_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15.0,
            check=False,
        )
        out = (p.stdout or "").strip()
        tail = out.splitlines()[-1] if out else f"rc={p.returncode}"
        return p.returncode == 0, _compact_one_line(tail, 80)
    except subprocess.TimeoutExpired:
        return False, "unittest timeout (15s)"
    except Exception as exc:
        return False, f"unittest error: {exc}"


def run_single_agent(
    *,
    wave_n: int,
    agent_idx: int,
    task: CodingTask,
    work_dir: Path,
    vibe_home: Path,
    out_dir: Path,
    expected_test_sha: str,
    barrier: threading.Barrier,
    vibe_bin: str,
    thinking: str,
    max_turns: int,
    time_limit_s: int,
    lane_tracker: LaneTracker,
    poller: WaveTelemetryPoller,
    mock: bool = False,
) -> dict[str, Any]:
    # Synchronize all concurrent agents in the wave
    try:
        barrier.wait(timeout=30.0)
    except threading.BrokenBarrierError:
        pass

    t0 = time.monotonic()
    tool_calls = 0
    turns = 0
    rc = 0
    assistant_summary = ""
    stderr_tail = ""
    usage: dict[str, Any] = {}
    vibe_outcome = "finished"

    if mock:
        # Pure-CPU mock agent: sleeps briefly, emits realistic events, applies mock fix, verifies unittest
        time.sleep(0.18 + 0.08 * (agent_idx % 4))
        turns = 1
        lane_tracker.emit_step(
            agent_idx=agent_idx,
            slug=task.slug,
            text=f"think: inspecting {task.title} bug in solution.py...\n",
            kind="think",
            turns=turns,
            tool_calls=tool_calls,
        )
        poller.note_tool_call()
        tool_calls += 1
        lane_tracker.emit_step(
            agent_idx=agent_idx,
            slug=task.slug,
            text="→ read_file solution.py [ok]\n",
            kind="tool",
            turns=turns,
            tool_calls=tool_calls,
        )
        time.sleep(0.15 + 0.05 * (agent_idx % 3))
        (work_dir / "solution.py").write_text(task.mock_fix_py, encoding="utf-8")
        poller.note_tool_call()
        tool_calls += 1
        turns = 2
        lane_tracker.emit_step(
            agent_idx=agent_idx,
            slug=task.slug,
            text="→ edit solution.py [ok]\n",
            kind="tool",
            turns=turns,
            tool_calls=tool_calls,
        )
        time.sleep(0.12)
        poller.note_tool_call()
        tool_calls += 1
        turns = 3
        lane_tracker.emit_step(
            agent_idx=agent_idx,
            slug=task.slug,
            text="→ bash: python3 -m unittest test_task.py [ok]\n",
            kind="tool",
            turns=turns,
            tool_calls=tool_calls,
        )
        usage = {"input_tokens": 2200, "output_tokens": 340, "cached_input_tokens": 1800, "total_tokens": 2540}
        assistant_summary = f"Fixed {task.title} in solution.py and verified unittest passes."
    else:
        env = os.environ.copy()
        env["VIBE_HOME"] = str(vibe_home)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            vibe_bin,
            "--workdir", str(work_dir),
            "--trust",
            "--auto-approve",
            "--output", "streaming",
            "--output-dir", str(out_dir),
            "--model", "sparkles-m5-nano",
            "--thinking", thinking,
            "--enabled-tools", "read_file",
            "--enabled-tools", "write_file",
            "--enabled-tools", "edit",
            "--enabled-tools", "bash",
            "--max-turns", str(max_turns),
            "--time-limit", str(time_limit_s),
            "--prompt", AGENT_PROMPT_TEMPLATE,
        ]
        stderr_path = out_dir / "vibe_stderr.log"
        err_fh = open(stderr_path, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=err_fh,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        err_fh.close()
        _register_proc(proc)
        seen_reasoning_turns = 0
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except json.JSONDecodeError:
                    continue
                ev_type = str(ev.get("type") or "")
                if ev_type == "reasoning":
                    txt = _compact_one_line(str(ev.get("text") or ""), 78)
                    seen_reasoning_turns += 1
                    # Keep stream crisp at high concurrency while showing live reasoning
                    if txt and (wave_n <= 4 or seen_reasoning_turns <= 2):
                        lane_tracker.emit_step(
                            agent_idx=agent_idx,
                            slug=task.slug,
                            text=f"think: {txt}\n",
                            kind="think",
                            turns=seen_reasoning_turns,
                            tool_calls=tool_calls,
                        )
                elif ev_type == "effect":
                    tool_calls += 1
                    poller.note_tool_call()
                    desc, ok_flag = _summarize_tool_effect(ev)
                    mark = "" if ok_flag is None else (" [ok]" if ok_flag else " [err]")
                    lane_tracker.emit_step(
                        agent_idx=agent_idx,
                        slug=task.slug,
                        text=f"→ {desc}{mark}\n",
                        kind="tool" if ok_flag is not False else "warn",
                        turns=max(1, seen_reasoning_turns),
                        tool_calls=tool_calls,
                    )
                elif ev_type == "message" and ev.get("role") == "assistant":
                    content = ev.get("content")
                    if isinstance(content, list):
                        parts = [str(c.get("text") or "") for c in content if isinstance(c, dict)]
                        assistant_summary = _compact_one_line(" ".join(parts), 96)
                    elif isinstance(content, str):
                        assistant_summary = _compact_one_line(content, 96)
            try:
                rc = int(proc.wait(timeout=max(15.0, float(time_limit_s) + 15.0)))
            except subprocess.TimeoutExpired:
                rc = _terminate_proc(proc, timeout_s=5.0)
        finally:
            _unregister_proc(proc)
            if proc.poll() is None:
                _terminate_proc(proc, timeout_s=5.0)

        if stderr_path.is_file():
            stderr_tail = _compact_one_line(stderr_path.read_text(encoding="utf-8", errors="replace")[-400:], 120)

        exp_path = out_dir / "export.json"
        if exp_path.is_file():
            try:
                exp = json.loads(exp_path.read_text(encoding="utf-8"))
                usage = dict(exp.get("usage") or {})
                vibe_outcome = str(exp.get("outcome") or vibe_outcome)
                steps = exp.get("steps")
                if isinstance(steps, int) and steps > 0:
                    turns = steps
                elif isinstance(steps, list) and steps:
                    turns = len(steps)
            except Exception:
                pass
        if turns == 0:
            turns = max(1, seen_reasoning_turns, tool_calls)

    elapsed_s = time.monotonic() - t0
    passed, verify_msg = run_unittest_verify(work_dir, expected_test_sha)
    poller.note_agent_done(passed, mock_tokens=int(usage.get("output_tokens") or 0) if mock else 0)

    lane_tracker.finish_agent(
        agent_idx=agent_idx,
        slug=task.slug,
        passed=passed,
        elapsed_s=elapsed_s,
        turns=turns,
        tool_calls=tool_calls,
        rc=rc,
        verify_msg=verify_msg,
    )

    return {
        "agent_idx": agent_idx,
        "slug": task.slug,
        "title": task.title,
        "passed": passed,
        "verify_msg": verify_msg,
        "rc": rc,
        "vibe_outcome": vibe_outcome,
        "wall_s": round(elapsed_s, 2),
        "turns": turns,
        "tool_calls": tool_calls,
        "usage": usage,
        "summary": assistant_summary,
        "stderr_tail": stderr_tail if not passed else "",
    }


# ============================================================================
# Wave Orchestration & Self-Verification
# ============================================================================

def verify_all_tasks_fail_before_fix() -> tuple[bool, list[str]]:
    """CPU-only sanity check that every starter stub fails its unittest and every mock fix passes."""
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="sparkles-task-verify-") as td:
        root = Path(td)
        for task in CODING_TASKS:
            d = root / task.slug
            d.mkdir(parents=True, exist_ok=True)
            (d / "solution.py").write_text(task.starter_py, encoding="utf-8")
            (d / "test_task.py").write_text(task.test_py, encoding="utf-8")
            sha = sha256_file(d / "test_task.py")
            ok_before, msg_before = run_unittest_verify(d, sha)
            if ok_before:
                errors.append(f"{task.slug}: starter stub unexpectedly PASSED unittest ({msg_before})")
            (d / "solution.py").write_text(task.mock_fix_py, encoding="utf-8")
            ok_after, msg_after = run_unittest_verify(d, sha)
            if not ok_after:
                errors.append(f"{task.slug}: mock fix FAILED unittest ({msg_after})")
    return len(errors) == 0, errors


def parse_waves(raw: str) -> list[int]:
    waves: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        n = int(tok)
        if n < 1 or n > len(CODING_TASKS):
            raise ValueError(f"Wave size {n} must be in 1..{len(CODING_TASKS)}")
        waves.append(n)
    if not waves:
        raise ValueError("At least one wave must be specified")
    return waves


def run_demo(args: argparse.Namespace) -> int:
    waves = parse_waves(args.waves)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear any prior board.jsonl in out_dir so recording starts fresh at t = 0.0s
    board_jsonl = out_dir / "board.jsonl"
    if board_jsonl.exists():
        board_jsonl.unlink()

    tmp_root = Path(tempfile.mkdtemp(prefix="sparkles-m5-vibe-demo-"))
    _MANAGED_DIRS.append(tmp_root)

    server_proc: subprocess.Popen[Any] | None = None
    base_url: str | None = args.server_url.rstrip("/") if args.server_url else None
    model_name = args.model_name or "Mistral-5-Nano"
    server_version = "v3.5.0"
    server_health_init: dict[str, Any] = {}
    server_health_final: dict[str, Any] = {}
    server_log_path = tmp_root / "sparkles_server.log"
    vibe_version = "mock" if args.mock else detect_vibe_version(args.vibe_bin)

    try:
        if not args.mock:
            if not base_url:
                if not args.model:
                    raise SystemExit(
                        "ERROR: --model (or SPARKLES_M5_MODEL / M5_MODEL env var) is required unless --mock or --server-url is set."
                    )
                model_path = Path(args.model).resolve()
                server_bin = Path(args.server_bin).resolve()
                if not server_bin.is_file():
                    raise SystemExit(f"ERROR: sparkles_server binary not found: {server_bin}")
                if not model_path.exists():
                    raise SystemExit(f"ERROR: M5 model directory not found: {model_path}")
                print(f"[demo] Launching sparkles_server --arch m5 ({server_bin})...", flush=True)
                server_proc, base_url, server_health_init = launch_sparkles_server(
                    server_bin=server_bin,
                    model_path=model_path,
                    host=args.host,
                    port=args.port,
                    extra_args=list(args.server_arg or []),
                    log_path=server_log_path,
                    ready_timeout_s=args.ready_timeout,
                )
            else:
                server_health_init = http_json(f"{base_url}/health", timeout=5.0)

            model_name = str(server_health_init.get("model") or model_name)
            server_version = str(server_health_init.get("version") or server_version)
            print(
                f"[demo] Server healthy: {server_version} model={model_name} "
                f"dense={server_health_init.get('dense_mode')} kv_fp8={server_health_init.get('kv_fp8')} "
                f"max_batch={server_health_init.get('max_batch')} lazy_graphs={server_health_init.get('lazy_graph_captures')}",
                flush=True,
            )
            print("[demo] Running 1 silent warmup request before recording...", flush=True)
            warm_health = run_silent_warmup(base_url, model_name)
            lazy_after_warm = int(warm_health.get("lazy_graph_captures") or 0)
            print(f"[demo] Warmup complete (lazy_graph_captures={lazy_after_warm}). Starting Rex board...", flush=True)

        board_title = format_board_title(server_version, waves)

        wave_summaries: list[dict[str, Any]] = []
        wave_results_by_n: dict[int, dict[str, Any]] = {}
        baseline_peak_tps: float | None = None
        all_waves_ok = True
        total_agents_all_waves = sum(waves)
        done_agents_total = 0
        global_peak_uma_gib = 0.0
        task_cursor = 0

        demo_layout = build_demo_layout(board_title)

        with RexBoardContext(
            name=board_title,
            preset="autoresearch",
            layout=demo_layout,
            board_dir=out_dir,
            enabled=args.rex,
            session=args.rex_session,
            title=board_title,
            poll_hw=not args.mock,
            query_gpu=not args.mock,
            hold_on_finish_s=args.hold,
        ) as board:
            # Pre-populate pending rows, bars, compact log, and 4 agent lanes so all panes are immediately crisp
            board.emit_header(
                title=board_title,
                state="RUNNING",
                done=0,
                total=total_agents_all_waves,
                kpis=[
                    {"label": "wave", "value": f"{waves[0]}x", "color": "cyan"},
                    {"label": "agents", "value": f"0/{waves[0]}", "color": "gold"},
                    {"label": "agg", "value": "0t/s", "color": "green"},
                    {"label": "peak", "value": "0t/s", "color": "gold"},
                    {"label": "cache", "value": "--", "color": "purple"},
                    {"label": "spec", "value": "--", "color": "cyan"},
                ],
                subtitle=f"{vibe_version} · isolated sandboxes · ground-truth unittest verification",
            )
            for wn in waves:
                board.emit_row(
                    f"wave_{wn}",
                    f"{wn}x Vibe",
                    done=0,
                    total=wn,
                    metrics={"ok": f"0/{wn}", "tools": "0", "agg": "--", "scale": "--"},
                    badge="PENDING",
                )
            board.emit_bars(
                [{"key": f"wave_{wn}", "label": f"{wn}x Vibe", "value": 0.0, "color": "muted", "tag": "PEND"} for wn in waves],
                max_value=100.0,
                unit=" t/s",
                subtitle="Peak Server Aggregate Decode Throughput (tok/s)",
            )
            board.emit_stream(
                f"Sparkles {server_version} · {model_name} · {vibe_version}\n"
                f"Waves: {', '.join(f'{w}x' for w in waves)} concurrent Vibe agents\n",
                pane="log",
                kind="label",
                state="RUNNING",
                subtitle="Wave & agent milestones",
            )
            for lane in range(NUM_AGENT_LANES):
                next_w = next((w for w in waves if w > lane), None)
                wait_msg = f"Waiting for {next_w}× wave..." if next_w else "Idle"
                board.emit_stream(
                    f"{wait_msg}\n",
                    pane=f"agent_{lane}",
                    kind="text",
                    state="IDLE",
                    subtitle=wait_msg,
                    clear=True,
                )

            wave_idx = 0
            while wave_idx < len(waves):
                wn = waves[wave_idx]
                # Select wn distinct tasks (rotating across waves, always unique within a wave)
                wave_tasks: list[CodingTask] = []
                for i in range(wn):
                    wave_tasks.append(CODING_TASKS[(task_cursor + i) % len(CODING_TASKS)])
                task_cursor = (task_cursor + wn) % len(CODING_TASKS)

                # Pre-provision isolated sandboxes & per-agent VIBE_HOME BEFORE timing the wave
                wave_dir = tmp_root / f"wave_{wave_idx}_{wn}x"
                sandboxes: list[tuple[CodingTask, Path, Path, Path, str]] = []
                api_base = f"{base_url}/v1" if base_url else "http://127.0.0.1:0/v1"
                cfg_toml = build_vibe_config_toml(api_base=api_base, model_name=model_name)
                for i, task in enumerate(wave_tasks):
                    wdir = wave_dir / f"agent_{i:02d}_{task.slug}_work"
                    vhome = wave_dir / f"agent_{i:02d}_{task.slug}_vibe_home"
                    odir = wave_dir / f"agent_{i:02d}_{task.slug}_out"
                    wdir.mkdir(parents=True, exist_ok=True)
                    vhome.mkdir(parents=True, exist_ok=True)
                    odir.mkdir(parents=True, exist_ok=True)
                    (wdir / "solution.py").write_text(task.starter_py, encoding="utf-8")
                    (wdir / "test_task.py").write_text(task.test_py, encoding="utf-8")
                    (vhome / "config.toml").write_text(cfg_toml, encoding="utf-8")
                    test_sha = sha256_file(wdir / "test_task.py")
                    sandboxes.append((task, wdir, vhome, odir, test_sha))

                slug_preview = ", ".join(t.slug for t in wave_tasks[:4]) + (", …" if wn > 4 else "")
                board.emit_stream(
                    f"▶ Wave {wn}× started ({wn} agents: {slug_preview})\n",
                    pane="log",
                    kind="label",
                    state="RUN",
                    subtitle=f"Wave {wave_idx + 1}/{len(waves)} · {wn}× concurrency",
                )
                lane_tracker = LaneTracker(board, wn, wave_tasks, waves)

                poller = WaveTelemetryPoller(
                    base_url=base_url,
                    board=board,
                    board_title=board_title,
                    wave_n=wn,
                    wave_idx=wave_idx,
                    total_waves=len(waves),
                    all_waves=waves,
                    wave_results=wave_results_by_n,
                    baseline_peak_tps=baseline_peak_tps,
                    done_agents_before_wave=done_agents_total,
                    total_agents_all_waves=total_agents_all_waves,
                    mock=args.mock,
                )
                poller.start()

                barrier = threading.Barrier(wn)
                agent_results: list[dict[str, Any] | None] = [None] * wn

                def _worker(idx: int, spec: tuple[CodingTask, Path, Path, Path, str]) -> None:
                    task_i, wdir_i, vhome_i, odir_i, sha_i = spec
                    agent_results[idx] = run_single_agent(
                        wave_n=wn,
                        agent_idx=idx,
                        task=task_i,
                        work_dir=wdir_i,
                        vibe_home=vhome_i,
                        out_dir=odir_i,
                        expected_test_sha=sha_i,
                        barrier=barrier,
                        vibe_bin=args.vibe_bin,
                        thinking=args.thinking,
                        max_turns=args.max_turns,
                        time_limit_s=args.time_limit,
                        lane_tracker=lane_tracker,
                        poller=poller,
                        mock=args.mock,
                    )

                t_wave0 = time.monotonic()
                threads = [
                    threading.Thread(target=_worker, args=(i, spec), name=f"vibe-{wn}x-{i}", daemon=True)
                    for i, spec in enumerate(sandboxes)
                ]
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
                wave_wall_s = time.monotonic() - t_wave0

                srv_stats = poller.stop()
                agents_list = [r for r in agent_results if r is not None]
                passed_n = sum(1 for r in agents_list if r["passed"])
                tools_total = sum(int(r["tool_calls"]) for r in agents_list)
                turns_total = sum(int(r["turns"]) for r in agents_list)
                all_passed = passed_n == wn and len(agents_list) == wn
                if not all_passed:
                    all_waves_ok = False

                wall_agg_tps = (srv_stats["decode_tokens"] / wave_wall_s) if wave_wall_s > 0 else 0.0
                peak_agg_tps = max(float(srv_stats["peak_agg_tps"]), wall_agg_tps)
                if baseline_peak_tps is None and peak_agg_tps > 0:
                    baseline_peak_tps = peak_agg_tps
                scale_vs_1x = (peak_agg_tps / baseline_peak_tps) if (baseline_peak_tps and baseline_peak_tps > 0) else 1.0
                global_peak_uma_gib = max(global_peak_uma_gib, float(srv_stats["max_uma_gib"]))

                wave_rec = {
                    "wave": wn,
                    "agents_total": wn,
                    "agents_passed": passed_n,
                    "all_passed": all_passed,
                    "tool_calls_total": tools_total,
                    "turns_total": turns_total,
                    "wall_s": round(wave_wall_s, 2),
                    "decode_tokens": srv_stats["decode_tokens"],
                    "prefill_tokens": srv_stats["prefill_tokens"],
                    "cached_tokens": srv_stats["cached_tokens"],
                    "peak_agg_tps": round(peak_agg_tps, 1),
                    "avg_active_agg_tps": srv_stats["avg_active_agg_tps"],
                    "wall_agg_tps": round(wall_agg_tps, 1),
                    "scale_vs_1x": round(scale_vs_1x, 2),
                    "prefix_cache_pct": srv_stats["prefix_cache_pct"],
                    "spec_accept_pct": srv_stats["spec_accept_pct"],
                    "max_active_slots": srv_stats["max_active_slots"],
                    "max_decoding_slots": srv_stats["max_decoding_slots"],
                    "max_kv_pages_used": srv_stats["max_kv_pages_used"],
                    "kv_pages_total": srv_stats["kv_pages_total"],
                    "max_uma_gib": srv_stats["max_uma_gib"],
                    "lazy_graph_captures": srv_stats["lazy_graph_captures"],
                    "agents": agents_list,
                }
                wave_summaries.append(wave_rec)
                wave_results_by_n[wn] = wave_rec
                done_agents_total += wn

                # Optional adaptive 16x wave if 8x ran crisply and --auto-16 is enabled
                if (
                    args.auto_16
                    and wn == 8
                    and 16 not in waves
                    and all_passed
                    and wave_wall_s <= args.auto_16_threshold_s
                ):
                    waves.append(16)
                    total_agents_all_waves += 16
                    board_title = format_board_title(server_version, waves)
                    board.emit_row(
                        "wave_16",
                        "16x Vibe",
                        done=0,
                        total=16,
                        metrics={"ok": "0/16", "tools": "0", "agg": "--", "scale": "--"},
                        badge="PENDING",
                    )
                    board.emit_stream(
                        f"▶ Auto-extending to 16× wave (8× finished in {wave_wall_s:.1f}s)\n",
                        pane="log",
                        kind="label",
                    )

                best_peak = max((w["peak_agg_tps"] for w in wave_summaries), default=peak_agg_tps)
                # Finalize row for this wave
                board.emit_row(
                    f"wave_{wn}",
                    f"{wn}x Vibe",
                    done=wn,
                    total=wn,
                    metrics={
                        "ok": f"{passed_n}/{wn}",
                        "tools": str(tools_total),
                        "agg": f"{peak_agg_tps:.0f}t/s",
                        "scale": f"{scale_vs_1x:.2f}x",
                    },
                    badge="PASS" if all_passed else "FAIL",
                    highlight=peak_agg_tps >= best_peak - 1e-6,
                )

                # Update scaling bar chart
                bar_items = []
                for w_k in waves:
                    if w_k in wave_results_by_n:
                        wr = wave_results_by_n[w_k]
                        bar_items.append({
                            "key": f"wave_{w_k}",
                            "label": f"{w_k}x Vibe",
                            "value": wr["peak_agg_tps"],
                            "color": "green" if wr["all_passed"] else "red",
                            "tag": f"{wr['scale_vs_1x']:.2f}x",
                        })
                    else:
                        bar_items.append({
                            "key": f"wave_{w_k}",
                            "label": f"{w_k}x Vibe",
                            "value": 0.0,
                            "color": "muted",
                            "tag": "PEND",
                        })
                board.emit_bars(
                    bar_items,
                    max_value=max(100.0, best_peak * 1.12),
                    unit=" t/s",
                    subtitle="Peak Server Aggregate Decode Throughput (tok/s)",
                )
                board.emit_header(
                    title=board_title,
                    state="RUNNING",
                    done=done_agents_total,
                    total=total_agents_all_waves,
                    spark=peak_agg_tps,
                    kpis=[
                        {"label": "wave", "value": f"{wn}x", "color": "cyan"},
                        {"label": "agents", "value": f"{passed_n}/{wn}", "color": "green" if all_passed else "red"},
                        {"label": "agg", "value": f"{srv_stats['avg_active_agg_tps']:.0f}t/s", "color": "green"},
                        {"label": "peak", "value": f"{best_peak:.0f}t/s", "color": "gold"},
                        {"label": "cache", "value": f"{srv_stats['prefix_cache_pct']:.1f}%", "color": "purple"},
                        {"label": "spec", "value": f"{srv_stats['spec_accept_pct']:.0f}%", "color": "cyan"},
                    ],
                    subtitle=(
                        f"Wave {wn}x {'PASS' if all_passed else 'FAIL'}: "
                        f"{passed_n}/{wn} verified · {tools_total} tools · "
                        f"peak {peak_agg_tps:.0f} t/s ({scale_vs_1x:.2f}x) · {wave_wall_s:.1f}s"
                    ),
                )
                board.emit_stream(
                    f"★ Wave {wn}× {'PASS' if all_passed else 'FAIL'}: "
                    f"{passed_n}/{wn} ok · {tools_total} tools · "
                    f"{peak_agg_tps:.0f}t/s ({scale_vs_1x:.2f}x) · "
                    f"cache {srv_stats['prefix_cache_pct']:.0f}% · {wave_wall_s:.1f}s\n",
                    pane="log",
                    kind="ok" if all_passed else "err",
                    state="PASS" if all_passed else "FAIL",
                )
                print(
                    f"[demo] Wave {wn}x {'PASS' if all_passed else 'FAIL'}: "
                    f"{passed_n}/{wn} pass | tools={tools_total} | turns={turns_total} | "
                    f"peak={peak_agg_tps:.1f} tok/s ({scale_vs_1x:.2f}x) | "
                    f"active_avg={srv_stats['avg_active_agg_tps']:.1f} tok/s | "
                    f"cache={srv_stats['prefix_cache_pct']:.1f}% | spec={srv_stats['spec_accept_pct']:.1f}% | "
                    f"wall={wave_wall_s:.1f}s",
                    flush=True,
                )
                wave_idx += 1

            if not args.mock and base_url:
                server_health_final = http_json(f"{base_url}/health", timeout=5.0)
                if int(server_health_final.get("lazy_graph_captures") or 0) != 0:
                    all_waves_ok = False
                    board.emit_stream(
                        f"ERROR: lazy_graph_captures={server_health_final.get('lazy_graph_captures')} != 0\n",
                        pane="log",
                        kind="err",
                    )

            total_passed = sum(w["agents_passed"] for w in wave_summaries)
            total_agents = sum(w["agents_total"] for w in wave_summaries)
            total_tools = sum(w["tool_calls_total"] for w in wave_summaries)
            best_wave = max(wave_summaries, key=lambda w: w["peak_agg_tps"])
            final_summary = (
                f"{total_passed}/{total_agents} Vibe agents PASS across {len(wave_summaries)} waves "
                f"({waves[0]}x→{waves[-1]}x) · {total_tools} tool calls · "
                f"peak {best_wave['peak_agg_tps']:.1f} tok/s ({best_wave['scale_vs_1x']:.2f}x at {best_wave['wave']}x)"
            )
            board.finish(ok=all_waves_ok, summary=final_summary)

        summary_payload = {
            "ok": all_waves_ok,
            "mock": bool(args.mock),
            "version": server_version,
            "model": model_name,
            "vibe_version": vibe_version,
            "waves": waves,
            "board_jsonl": str(board_jsonl),
            "total_agents": sum(w["agents_total"] for w in wave_summaries),
            "total_passed": sum(w["agents_passed"] for w in wave_summaries),
            "total_tool_calls": sum(w["tool_calls_total"] for w in wave_summaries),
            "total_turns": sum(w["turns_total"] for w in wave_summaries),
            "peak_uma_gib": round(global_peak_uma_gib, 2),
            "lazy_graph_captures": int(server_health_final.get("lazy_graph_captures") or 0),
            "server_health_init": server_health_init,
            "server_health_final": server_health_final,
            "wave_summaries": wave_summaries,
        }
        summary_path = out_dir / "summary.json"
        summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[demo] Wrote {board_jsonl} and {summary_path}", flush=True)
        return 0 if all_waves_ok else 1

    finally:
        if server_proc is not None:
            _unregister_proc(server_proc)
            rc = _terminate_proc(server_proc, timeout_s=15.0)
            print(f"[demo] sparkles_server exited with rc={rc}", flush=True)
        cleanup_all()


# ============================================================================
# Pure-CPU Board Re-Projector (`--reformat-board <in.jsonl> <out.jsonl>`)
# ============================================================================

_WAVE_ROW_KEY_RE = re.compile(r"^wave_(\d+)$")
_WAVE_BANNER_RE = re.compile(
    r"===\s*WAVE\s+(\d+)x\s+MISTRAL\s+VIBE\s+AGENTS\s*\(\d+\s+parallel\s+sandboxes:\s*([^)]+)\)\s*==="
)
_WAVE_SUMMARY_RE = re.compile(
    r"^WAVE\s+(\d+)x\s+(PASS|FAIL):\s*(\d+/\d+)\s+verified,\s*(\d+)\s+tool calls,\s*(\d+)\s+turns,\s*"
    r"peak\s+([0-9.]+)\s+tok/s\s+agg\s*\(([0-9.]+x)\),\s*([0-9.]+)%\s+prefix cache,\s*([0-9.]+)%\s+spec,\s*wall\s+([0-9.]+s)"
)
_AGENT_LINE_RE = re.compile(r"^\[vibe-(\d+)/([A-Za-z0-9_-]+)\]\s*(.*)$")
_AGENT_PASS_RE = re.compile(
    r"^✓\s*unittest\s+PASS\s*\(([0-9.]+s),\s*(\d+)\s*(?:turns|t),\s*(\d+)\s*tools\)"
)
_AGENT_FAIL_RE = re.compile(r"^✗\s*unittest\s+FAIL\s*\(([0-9.]+s)[^)]*\):?\s*(.*)$")
_BASH_LINE_RE = re.compile(r"^(?:->|→)\s*bash:\s*(.*?)(\s*\[(?:ok|err)\])?\s*$")
_VERSION_RE = re.compile(r"Sparkles\s+(v[0-9A-Za-z._-]+)")
_WAVE_SUBTITLE_RATIO_RE = re.compile(r"\bWave\s+(\d+)/(\d+)\b")


def _clean_stream_body(body: str) -> str:
    s = body.strip()
    m_bash = _BASH_LINE_RE.match(s)
    if m_bash:
        cmd_raw = m_bash.group(1)
        mark = m_bash.group(2) or ""
        cleaned = _compact_one_line(clean_bash_command(cmd_raw), 64)
        return f"→ bash: {cleaned}{mark}"
    if s.startswith("-> "):
        s = "→ " + s[3:]
    s = _TMP_SANDBOX_DIR_RE.sub("", s)
    s = _TMP_SANDBOX_ANY_RE.sub(".", s)
    return s


def reformat_board_jsonl(in_path: str | Path, out_path: str | Path) -> dict[str, Any]:
    """Re-project a recorded `board.jsonl` into the Left-Condensed + Right 2x2 Agents layout (100% CPU)."""
    src = Path(in_path)
    dst = Path(out_path)
    events = load_board_events(src)
    if not events:
        raise ValueError(f"No events found in {src}")

    # Pass 1: discover all waves, server version, and task slug lists per wave
    wave_set: set[int] = set()
    server_version = "v3.5.0"
    created_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for ev in events:
        ev_k = ev.get("ev")
        if ev_k == "meta":
            if ev.get("created_utc"):
                created_utc = str(ev["created_utc"])
            m_v = _VERSION_RE.search(str(ev.get("title") or ""))
            if m_v:
                server_version = m_v.group(1)
        elif ev_k == "row":
            m_w = _WAVE_ROW_KEY_RE.match(str(ev.get("key") or ""))
            if m_w:
                wave_set.add(int(m_w.group(1)))
        elif ev_k == "bars":
            for it in ev.get("items") or []:
                m_w = _WAVE_ROW_KEY_RE.match(str(it.get("key") or ""))
                if m_w:
                    wave_set.add(int(m_w.group(1)))

    waves = sorted(wave_set) if wave_set else [1, 2, 4, 8]
    total_agents_all = sum(waves)
    board_title = format_board_title(server_version, waves)
    layout = build_demo_layout(board_title)
    layout_dict = serialize_layout(layout)
    panes_meta = [{"id": p.id, "title": p.title, "widget": p.widget} for p in collect_panes(layout)]
    task_titles = {t.slug: t.title for t in CODING_TASKS}

    out_events: list[dict[str, Any]] = []

    def _emit(rec: dict[str, Any], t_val: float) -> None:
        r = dict(rec)
        r["t"] = round(float(t_val), 4)
        out_events.append(r)

    # Emit authoritative meta with exact custom layout tree
    _emit(
        {
            "ev": "meta",
            "title": board_title,
            "preset": "autoresearch",
            "panes": panes_meta,
            "layout": layout_dict,
            "created_utc": created_utc,
        },
        0.0,
    )

    # Pre-seed all waves as PENDING rows + 4 IDLE agent panes at t=0.0 for zero-jump replay
    for wn in waves:
        _emit(
            {
                "ev": "row",
                "pane": "scores",
                "key": f"wave_{wn}",
                "label": f"{wn}x Vibe",
                "badge": "PENDING",
                "highlight": False,
                "progress": 0.0,
                "done": 0,
                "total": wn,
                "metrics": {"ok": f"0/{wn}", "tools": "0", "agg": "--", "scale": "--"},
            },
            0.0,
        )
    for lane in range(NUM_AGENT_LANES):
        next_w = next((w for w in waves if w > lane), None)
        wait_msg = f"Waiting for {next_w}× wave..." if next_w else "Idle"
        _emit(
            {
                "ev": "stream",
                "pane": f"agent_{lane}",
                "kind": "text",
                "text": f"{wait_msg}\n",
                "clear": True,
                "state": "IDLE",
                "subtitle": wait_msg,
            },
            0.0,
        )

    cur_wave = waves[0]
    cur_wave_idx = 0
    lane_assigned: dict[int, list[tuple[int, str]]] = {i: [] for i in range(NUM_AGENT_LANES)}
    lane_done: dict[int, set[int]] = {i: set() for i in range(NUM_AGENT_LANES)}
    lane_failed: dict[int, set[int]] = {i: set() for i in range(NUM_AGENT_LANES)}
    agent_turns: dict[tuple[int, int], int] = {}
    agent_tools: dict[tuple[int, int], int] = {}

    for ev in events:
        ev_k = ev.get("ev")
        t_val = float(ev.get("t", 0.0))

        if ev_k == "meta":
            continue

        if ev_k == "hw":
            _emit({"ev": "hw", "pane": "header", "hw": dict(ev.get("hw") or {})}, t_val)
            continue

        if ev_k == "header":
            rec = dict(ev)
            rec.pop("seq", None)
            rec["pane"] = "header"
            rec["title"] = board_title
            if rec.get("total") is not None:
                rec["total"] = total_agents_all
            if isinstance(rec.get("subtitle"), str):
                rec["subtitle"] = _WAVE_SUBTITLE_RATIO_RE.sub(
                    lambda m: f"Wave {m.group(1)}/{len(waves)}",
                    rec["subtitle"],
                )
            _emit(rec, t_val)
            continue

        if ev_k == "row":
            m_raw = ev.get("metrics") or {}
            if isinstance(m_raw, dict):
                ok_val = str(m_raw.get("ok") or m_raw.get("tests") or m_raw.get("done") or "--")
                tools_val = str(m_raw.get("tools") or "0")
                agg_val = str(m_raw.get("agg") or "--")
                if agg_val == "0t/s" and str(ev.get("badge") or "").upper() == "PENDING":
                    agg_val = "--"
                scale_val = str(m_raw.get("scale") or "--")
                compact_metrics: dict[str, str] = {
                    "ok": ok_val,
                    "tools": tools_val,
                    "agg": agg_val,
                    "scale": scale_val,
                }
            else:
                compact_metrics = {}
            rec = {
                "ev": "row",
                "pane": "scores",
                "key": str(ev.get("key") or ""),
                "label": str(ev.get("label") or ev.get("key") or ""),
                "badge": str(ev.get("badge") or ""),
                "highlight": bool(ev.get("highlight", False)),
                "metrics": compact_metrics,
            }
            if ev.get("progress") is not None:
                rec["progress"] = ev["progress"]
            if ev.get("done") is not None:
                rec["done"] = ev["done"]
            if ev.get("total") is not None:
                rec["total"] = ev["total"]
            _emit(rec, t_val)
            continue

        if ev_k == "bars":
            raw_items = list(ev.get("items") or [])
            by_key = {str(it.get("key") or ""): dict(it) for it in raw_items}
            ordered_items: list[dict[str, Any]] = []
            for wn in waves:
                k = f"wave_{wn}"
                if k in by_key:
                    ordered_items.append(by_key[k])
                else:
                    ordered_items.append({
                        "key": k,
                        "label": f"{wn}x Vibe",
                        "value": 0.0,
                        "color": "muted",
                        "tag": "PEND",
                    })
            rec = {
                "ev": "bars",
                "pane": "bars",
                "items": ordered_items,
                "unit": str(ev.get("unit") or " t/s"),
                "clear": bool(ev.get("clear", False)),
            }
            if ev.get("max_value") is not None:
                rec["max_value"] = ev["max_value"]
            if ev.get("subtitle"):
                rec["subtitle"] = ev["subtitle"]
            _emit(rec, t_val)
            continue

        if ev_k == "stream":
            raw_text = str(ev.get("text") or "")
            stripped = raw_text.strip()
            if not stripped:
                continue

            # 1. Wave start banner -> condensed log + reset/populate 4 right-split agent panes
            m_wb = _WAVE_BANNER_RE.search(stripped)
            if m_wb:
                wn = int(m_wb.group(1))
                slugs = [x.strip() for x in m_wb.group(2).split(",") if x.strip()]
                cur_wave = wn
                cur_wave_idx += 1
                lane_assigned = {i: [] for i in range(NUM_AGENT_LANES)}
                lane_done = {i: set() for i in range(NUM_AGENT_LANES)}
                lane_failed = {i: set() for i in range(NUM_AGENT_LANES)}
                for idx, sl in enumerate(slugs):
                    lane_assigned[idx % NUM_AGENT_LANES].append((idx, sl))

                preview = ", ".join(slugs[:4]) + (", …" if len(slugs) > 4 else "")
                _emit(
                    {
                        "ev": "stream",
                        "pane": "log",
                        "kind": "label",
                        "text": f"▶ Wave {wn}× started ({wn} agents: {preview})\n",
                        "clear": False,
                        "state": "RUN",
                        "subtitle": f"Wave {cur_wave_idx}/{len(waves)} · {wn}× concurrency",
                    },
                    t_val,
                )
                for lane in range(NUM_AGENT_LANES):
                    pane = f"agent_{lane}"
                    assigned = lane_assigned[lane]
                    if not assigned:
                        next_w = next((w for w in waves if w > lane), None)
                        wait_msg = f"Waiting for {next_w}× wave..." if next_w else "Idle"
                        _emit(
                            {
                                "ev": "stream",
                                "pane": pane,
                                "kind": "text",
                                "text": f"{wait_msg}\n",
                                "clear": True,
                                "state": "IDLE",
                                "subtitle": wait_msg,
                            },
                            t_val,
                        )
                    elif len(assigned) == 1:
                        idx0, sl0 = assigned[0]
                        t_title = task_titles.get(sl0, sl0)
                        _emit(
                            {
                                "ev": "stream",
                                "pane": pane,
                                "kind": "label",
                                "text": f"▶ vibe-{idx0 + 1}/{sl0}: {t_title}\n",
                                "clear": True,
                                "state": "RUN",
                                "subtitle": f"[Wave {wn}×] vibe-{idx0 + 1}/{sl0} · starting",
                            },
                            t_val,
                        )
                    else:
                        sl_list = ", ".join(f"vibe-{i + 1}/{sl}" for i, sl in assigned)
                        _emit(
                            {
                                "ev": "stream",
                                "pane": pane,
                                "kind": "label",
                                "text": f"▶ Wave {wn}× lane {lane + 1}: {sl_list}\n",
                                "clear": True,
                                "state": "RUN",
                                "subtitle": f"[Wave {wn}×] {len(assigned)} parallel agents · starting",
                            },
                            t_val,
                        )
                continue

            # 2. Wave completion summary -> condensed 1-line log milestone + finalize lane states
            m_ws = _WAVE_SUMMARY_RE.match(stripped)
            if m_ws:
                wn = int(m_ws.group(1))
                status_s = m_ws.group(2)
                verified_s = m_ws.group(3)
                tools_s = m_ws.group(4)
                peak_f = float(m_ws.group(6))
                scale_s = m_ws.group(7)
                cache_f = float(m_ws.group(8))
                wall_s = m_ws.group(10)
                _emit(
                    {
                        "ev": "stream",
                        "pane": "log",
                        "kind": "ok" if status_s == "PASS" else "err",
                        "text": (
                            f"★ Wave {wn}× {status_s}: {verified_s} ok · {tools_s} tools · "
                            f"{peak_f:.0f}t/s ({scale_s}) · cache {cache_f:.0f}% · {wall_s}\n"
                        ),
                        "clear": False,
                        "state": status_s,
                    },
                    t_val,
                )
                continue

            # 3. Per-agent live event -> route to agent_{idx % 4} pane + log completions
            m_ag = _AGENT_LINE_RE.match(stripped)
            if m_ag:
                agent_num = int(m_ag.group(1))
                slug = m_ag.group(2)
                body_raw = m_ag.group(3)
                agent_idx = max(0, agent_num - 1)
                lane = agent_idx % NUM_AGENT_LANES
                pane = f"agent_{lane}"
                akey = (cur_wave_idx, agent_idx)
                ev_kind = str(ev.get("kind") or "text")
                pref = "" if cur_wave <= NUM_AGENT_LANES else f"[vibe-{agent_num}/{slug}] "

                m_pass = _AGENT_PASS_RE.match(body_raw)
                m_fail = _AGENT_FAIL_RE.match(body_raw)
                if m_pass or m_fail:
                    lane_done[lane].add(agent_idx)
                    if m_fail:
                        lane_failed[lane].add(agent_idx)
                    assigned_cnt = max(1, len(lane_assigned[lane]))
                    if len(lane_done[lane]) >= assigned_cnt:
                        lane_state = "ERR" if lane_failed[lane] else "PASS"
                    else:
                        lane_state = "RUN"

                    if m_pass:
                        wall_s, turns_s, tools_s = m_pass.group(1), m_pass.group(2), m_pass.group(3)
                        sub = f"[Wave {cur_wave}×] vibe-{agent_num}/{slug} · {turns_s}t · {tools_s} tools · PASS"
                        _emit(
                            {
                                "ev": "stream",
                                "pane": pane,
                                "kind": "ok",
                                "text": f"{pref}✓ unittest PASS ({wall_s}, {turns_s}t, {tools_s} tools)\n",
                                "clear": False,
                                "state": lane_state,
                                "subtitle": sub,
                            },
                            t_val,
                        )
                        _emit(
                            {
                                "ev": "stream",
                                "pane": "log",
                                "kind": "ok",
                                "text": f"✓ vibe-{agent_num}/{slug} PASS ({wall_s})\n",
                                "clear": False,
                            },
                            t_val,
                        )
                    else:
                        wall_s, reason_s = m_fail.group(1), m_fail.group(2)
                        t_cnt = max(1, agent_turns.get(akey, 1))
                        tl_cnt = agent_tools.get(akey, 0)
                        sub = f"[Wave {cur_wave}×] vibe-{agent_num}/{slug} · {t_cnt}t · {tl_cnt} tools · FAIL"
                        _emit(
                            {
                                "ev": "stream",
                                "pane": pane,
                                "kind": "err",
                                "text": f"{pref}✗ unittest FAIL ({wall_s}): {reason_s}\n",
                                "clear": False,
                                "state": lane_state,
                                "subtitle": sub,
                            },
                            t_val,
                        )
                        _emit(
                            {
                                "ev": "stream",
                                "pane": "log",
                                "kind": "err",
                                "text": f"✗ vibe-{agent_num}/{slug} FAIL ({wall_s})\n",
                                "clear": False,
                            },
                            t_val,
                        )
                    continue

                # Regular live think / tool step
                cleaned_body = _clean_stream_body(body_raw)
                if ev_kind == "think" or cleaned_body.startswith("think:"):
                    agent_turns[akey] = agent_turns.get(akey, 0) + 1
                elif ev_kind in ("tool", "warn") or cleaned_body.startswith("→ "):
                    agent_tools[akey] = agent_tools.get(akey, 0) + 1
                    if akey not in agent_turns:
                        agent_turns[akey] = 1
                t_cnt = max(1, agent_turns.get(akey, 1))
                tl_cnt = agent_tools.get(akey, 0)
                sub = f"[Wave {cur_wave}×] vibe-{agent_num}/{slug} · {t_cnt}t · {tl_cnt} tools"
                _emit(
                    {
                        "ev": "stream",
                        "pane": pane,
                        "kind": ev_kind,
                        "text": f"{pref}{cleaned_body}\n",
                        "clear": False,
                        "state": "RUN",
                        "subtitle": sub,
                    },
                    t_val,
                )
                continue

            # 4. Intro banner or auto-extend notice -> condensed log pane
            if stripped.startswith("Sparkles ") and "Waves:" in stripped:
                first_line = stripped.splitlines()[0]
                waves_csv = ", ".join(f"{w}x" for w in waves)
                _emit(
                    {
                        "ev": "stream",
                        "pane": "log",
                        "kind": "label",
                        "text": f"{first_line}\nWaves: {waves_csv} concurrent Vibe agents\n",
                        "clear": False,
                        "state": "RUNNING",
                        "subtitle": "Wave & agent milestones",
                    },
                    t_val,
                )
            elif stripped.startswith("Auto-extending demo to "):
                _emit(
                    {
                        "ev": "stream",
                        "pane": "log",
                        "kind": "label",
                        "text": f"▶ {stripped}\n",
                        "clear": False,
                    },
                    t_val,
                )
            else:
                _emit(
                    {
                        "ev": "stream",
                        "pane": "log",
                        "kind": str(ev.get("kind") or "text"),
                        "text": _clean_stream_body(stripped) + "\n",
                        "clear": False,
                    },
                    t_val,
                )
            continue

        if ev_k == "finish":
            rec = dict(ev)
            rec.pop("seq", None)
            if isinstance(rec.get("summary"), str):
                rec["summary"] = rec["summary"].replace("->", "→")
            _emit(rec, t_val)
            continue

    # Assign clean sequential seq numbers and write atomically
    lines: list[str] = []
    for idx, rec in enumerate(out_events, start=1):
        rec["seq"] = idx
        lines.append(json.dumps(rec, separators=(",", ":"), ensure_ascii=False))
    atomic_write_text(dst, "\n".join(lines) + "\n")

    return {
        "input": str(src),
        "output": str(dst),
        "title": board_title,
        "waves": waves,
        "events_in": len(events),
        "events_out": len(out_events),
        "panes": [p["id"] for p in panes_meta],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Record a live Sparkles Mistral 5 Nano + Mistral Vibe coding-agent concurrency scaling Rex board."
    )
    ap.add_argument(
        "--model",
        default=os.environ.get("SPARKLES_M5_MODEL") or os.environ.get("M5_MODEL") or "",
        help="Path to Mistral-5-Nano model directory (or set SPARKLES_M5_MODEL).",
    )
    ap.add_argument(
        "--model-name",
        default="",
        help="Optional served model ID override (default: discovered from /health).",
    )
    ap.add_argument(
        "--server-bin",
        default=str(REPO_ROOT / "build" / "sparkles_server"),
        help="Path to sparkles_server binary.",
    )
    ap.add_argument(
        "--server-url",
        default="",
        help="Optional URL of an already-running sparkles_server (skips launching a local server).",
    )
    ap.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="Extra argument forwarded to sparkles_server (repeatable; default uses canonical zero-flag M5 defaults).",
    )
    ap.add_argument(
        "--vibe-bin",
        default=shutil.which("vibe") or "vibe",
        help="Path to Mistral Vibe CLI binary.",
    )
    ap.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "demos" / "m5_nano_vibe_scaling"),
        help="Output directory for board.jsonl and summary.json.",
    )
    ap.add_argument(
        "--waves",
        default="1,2,4,8",
        help="Comma-separated concurrency wave sizes in 1..16 (default: 1,2,4,8).",
    )
    ap.add_argument(
        "--auto-16",
        action="store_true",
        help="Automatically append a 16x wave if 8x passes cleanly within --auto-16-threshold-s.",
    )
    ap.add_argument(
        "--auto-16-threshold-s",
        type=float,
        default=45.0,
        help="Wall-time threshold (seconds) for --auto-16 (default: 45.0).",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host for local sparkles_server.")
    ap.add_argument("--port", type=int, default=0, help="TCP port for local sparkles_server (0 = auto free port).")
    ap.add_argument("--ready-timeout", type=float, default=240.0, help="Server startup readiness timeout (s).")
    ap.add_argument("--thinking", default="low", help="Vibe --thinking level (default: low).")
    ap.add_argument("--max-turns", type=int, default=10, help="Vibe --max-turns per agent (default: 10).")
    ap.add_argument("--time-limit", type=int, default=90, help="Vibe --time-limit seconds per agent (default: 90).")
    ap.add_argument("--rex", action="store_true", help="Open a live native Rex board window during recording.")
    ap.add_argument("--rex-session", default=DEFAULT_SESSION, help="Rex session name (default: sparkles).")
    ap.add_argument("--hold", type=float, default=0.0, help="Seconds to hold Rex window after finish.")
    ap.add_argument("--mock", action="store_true", help="Pure-CPU mock mode (no GPU, verifies layout/replay/unittests).")
    ap.add_argument(
        "--verify-tasks",
        action="store_true",
        help="Verify all 16 coding tasks (starter fails unittest, reference fix passes) and exit.",
    )
    ap.add_argument(
        "--reformat-board",
        nargs=2,
        metavar=("IN_JSONL", "OUT_JSONL"),
        default=None,
        help="Pure-CPU: re-project an existing recorded board.jsonl into the Left-Condensed + Right 2x2 Agents layout.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    def _on_signal(signum: int, _frame: Any) -> None:
        cleanup_all()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    args = build_arg_parser().parse_args(argv)
    if args.reformat_board:
        info = reformat_board_jsonl(args.reformat_board[0], args.reformat_board[1])
        print(json.dumps(info, indent=2))
        return 0
    if args.verify_tasks:
        ok, errs = verify_all_tasks_fail_before_fix()
        if ok:
            print(f"Verified all {len(CODING_TASKS)} coding tasks (starter FAIL -> fix PASS).")
            return 0
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    return run_demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
