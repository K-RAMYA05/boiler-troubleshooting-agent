"""Tool definitions exposed to the model, bound to a single case per session."""
from __future__ import annotations

import json
from collections import deque

from . import analytics as A
from .data import DataPack

WINDOW_START, WINDOW_END = -2395, 0
DEFAULT_BASELINE = (-2395, -1800)
DEFAULT_RECENT = (-300, 0)

_INT = {"type": "integer"}

TOOL_SPECS = [
    {
        "name": "get_unit_context",
        "description": (
            "Plant model lookup. Returns a unit's title, process families/streams and instrumented tags "
            "(with descriptions and engineering units), plus its upstream and downstream neighbours in the "
            "process graph up to `depth` hops, with the stream family of each edge and whether it is a "
            "recirculation (back) edge, and the tags available on each neighbour. Use it to know which "
            "signals can corroborate or explain behaviour at a unit and to build a source chain."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "unit": {"type": "string", "description": "e.g. equipment/economizer"},
                "depth": {"type": "integer", "description": "graph hops to include (1-4, default 2)"},
            },
            "required": ["unit"],
            "additionalProperties": False,
        },
    },
    {
        "name": "scan_case",
        "description": (
            "Screens EVERY tag of this case's telemetry window (offset_s -2395..0, 5 s samples, 0 = query time) "
            "and ranks them by an anomaly score. For each tag: baseline vs recent level shift (in baseline SDs), "
            "time of sustained departure from baseline, best single mean-shift change point, flatline "
            "(frozen value) statistics compared with the tag's own baseline behaviour, noise-ratio change and "
            "spike count. Scores are heuristics for triage, not conclusions: confirm with inspect_tag / "
            "get_timeseries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "baseline_start_s": _INT | {"description": "default -2395"},
                "baseline_end_s": _INT | {"description": "default -1800"},
                "recent_start_s": _INT | {"description": "default -300"},
                "recent_end_s": _INT | {"description": "default 0"},
                "top_n": _INT | {"description": "how many tags to return in detail (default 12)"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_tag",
        "description": (
            "Detailed diagnostics for one tag: all statistics from scan_case plus a 60 s-bucket profile "
            "(mean/min/max) of the whole window, so you can see the shape of the event (step, ramp, "
            "oscillation, freeze, spike, recovery). Baseline/recent windows are adjustable."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tag": {"type": "string"},
                "baseline_start_s": _INT,
                "baseline_end_s": _INT,
                "recent_start_s": _INT,
                "recent_end_s": _INT,
            },
            "required": ["tag"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_timeseries",
        "description": (
            "Raw or bucketed values for up to 6 tags between start_s and end_s (offset seconds, <= 0). "
            "step_s=5 returns raw samples (max 120 rows per call); larger steps return bucket mean/min/max."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"type": "string"}},
                "start_s": _INT,
                "end_s": _INT,
                "step_s": _INT | {"description": "5 = raw; default 60"},
            },
            "required": ["tags", "start_s", "end_s"],
            "additionalProperties": False,
        },
    },
    {
        "name": "lagged_correlation",
        "description": (
            "Cross-correlation between two tags over a window, to test coupling and which one moves first "
            "(lead/lag). Positive lag_s means tag_a changes before tag_b. Uses first differences by default "
            "so shared slow trends do not dominate; set use_diff=false to correlate levels."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tag_a": {"type": "string"},
                "tag_b": {"type": "string"},
                "start_s": _INT,
                "end_s": _INT,
                "max_lag_s": _INT | {"description": "default 120"},
                "use_diff": {"type": "boolean"},
            },
            "required": ["tag_a", "tag_b"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_tags",
        "description": (
            "Compares two related tags (e.g. redundant left/right or A/B sensors, or a sensor and the "
            "variable that physically drives it): correlation in the baseline vs recent window, and the "
            "behaviour of their difference (a-b) — level shift and change point. A sensor-only fault "
            "typically shows as one tag diverging from a partner that keeps behaving normally."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "tag_a": {"type": "string"},
                "tag_b": {"type": "string"},
                "baseline_start_s": _INT,
                "baseline_end_s": _INT,
                "recent_start_s": _INT,
                "recent_end_s": _INT,
            },
            "required": ["tag_a", "tag_b"],
            "additionalProperties": False,
        },
    },
]

_TYPES = {"string": str, "integer": int, "boolean": bool, "array": list}


def validate(name: str, args) -> str | None:
    """Validate a parsed tool input against its schema (eager streaming means no server-side check)."""
    spec = next((t for t in TOOL_SPECS if t["name"] == name), None)
    if spec is None:
        return f"unknown tool {name!r}"
    if not isinstance(args, dict):
        return "tool input must be a JSON object"
    sch = spec["input_schema"]
    for r in sch.get("required", []):
        if r not in args:
            return f"missing required field {r!r}"
    for k, v in args.items():
        if k not in sch["properties"]:
            return f"unexpected field {k!r}"
        typ = _TYPES[sch["properties"][k]["type"]]
        if typ is int and isinstance(v, bool) or not isinstance(v, typ):
            if not (typ is int and isinstance(v, float) and v.is_integer()):
                return f"field {k!r} must be {sch['properties'][k]['type']}"
    return None


class CaseTools:
    def __init__(self, pack: DataPack, case_id: str):
        self.pack = pack
        self.case_id = case_id
        self.df = pack.case_frame(case_id)
        self.tags = pack.tag_names

    # ----------------------------------------------------------------- helpers
    def _tag(self, tag: str) -> str:
        if tag not in self.tags:
            raise KeyError(f"unknown tag {tag!r}. Known tags: {', '.join(self.tags)}")
        return tag

    def _meta(self, tag: str) -> dict:
        m = self.pack.tag_meta(tag)
        return {"tag": tag, "unit": m["unit"], "description": m["description"], "units": m["units"]}

    @staticmethod
    def _windows(a: dict) -> tuple[tuple[int, int], tuple[int, int]]:
        b = (int(a.get("baseline_start_s", DEFAULT_BASELINE[0])), int(a.get("baseline_end_s", DEFAULT_BASELINE[1])))
        r = (int(a.get("recent_start_s", DEFAULT_RECENT[0])), int(a.get("recent_end_s", DEFAULT_RECENT[1])))
        return b, r

    # ------------------------------------------------------------------- tools
    def get_unit_context(self, unit: str, depth: int = 2) -> dict:
        depth = max(1, min(int(depth), 4))
        units, tags, edges = self.pack.units, self.pack.tags, self.pack.edges
        if unit not in set(units["unit"]):
            raise KeyError(f"unknown unit {unit!r}. Known: {', '.join(units['unit'])}")

        def unit_info(u: str) -> dict:
            row = units[units["unit"] == u].iloc[0]
            tg = tags[tags["unit"] == u]
            return {
                "unit": u,
                "title": row["title"],
                "families": row["families"],
                "streams": row["streams"],
                "tags": [f"{r.tag} — {r.description} [{r.units}]" for r in tg.itertuples()] or "no instrumented tags",
            }

        def walk(direction: str) -> list[dict]:
            seen, out, q = {unit}, [], deque([(unit, 0)])
            while q:
                u, d = q.popleft()
                if d >= depth:
                    continue
                nxt = edges[edges["target" if direction == "up" else "source"] == u]
                for e in nxt.itertuples():
                    v = e.source if direction == "up" else e.target
                    out.append({
                        "hop": d + 1,
                        "edge": f"{e.source} -> {e.target}",
                        "family": e.family,
                        "back_edge": bool(e.back_edge),
                    })
                    if v not in seen:
                        seen.add(v)
                        q.append((v, d + 1))
            return out

        up, down = walk("up"), walk("down")
        neighbours = sorted({e["edge"].split(" -> ")[0] for e in up} | {e["edge"].split(" -> ")[1] for e in down})
        neighbours = [n for n in neighbours if n != unit]
        return {
            "unit": unit_info(unit),
            "upstream_edges": up,
            "downstream_edges": down,
            "neighbour_units": [unit_info(n) for n in neighbours],
            "note": "back_edge=true marks recirculation loops (e.g. solids or return air back to the hearth).",
        }

    def scan_case(self, **a) -> dict:
        b, r = self._windows(a)
        top_n = int(a.get("top_n", 12))
        rows = []
        for tag in self.tags:
            f = A.tag_features(self.df[tag], b, r)
            rows.append((A.anomaly_score(f), tag, f))
        rows.sort(key=lambda x: -x[0])
        detail = []
        for score, tag, f in rows[:top_n]:
            fl = f.get("flatline", {})
            detail.append({
                **self._meta(tag),
                "anomaly_score": score,
                "baseline_median": f.get("baseline_median"),
                "recent_mean": f.get("recent_mean"),
                "last_value": f.get("last_value"),
                "shift_in_baseline_sd": f.get("shift_in_baseline_sd"),
                "sustained_departure_from_baseline": f.get("sustained_departure_from_baseline"),
                "change_point": f.get("change_point"),
                "flatline": {k: fl.get(k) for k in (
                    "longest_constant_run_s", "longest_run_from_s", "longest_run_to_s",
                    "longest_run_value", "baseline_longest_run_s", "constant_run_at_end_s")},
                "diff_std_ratio_recent_vs_baseline": f.get("diff_std_ratio_recent_vs_baseline"),
                "spike_count": f.get("spikes", {}).get("count"),
            })
        return {
            "case_id": self.case_id,
            "window_s": [WINDOW_START, WINDOW_END],
            "baseline_window_s": list(b),
            "recent_window_s": list(r),
            "top_tags": detail,
            "all_scores": {tag: score for score, tag, _ in rows},
        }

    def inspect_tag(self, tag: str, **a) -> dict:
        tag = self._tag(tag)
        b, r = self._windows(a)
        f = A.tag_features(self.df[tag], b, r)
        prof = A.bucket(self.df[tag], 60)
        return {
            **self._meta(tag),
            "case_id": self.case_id,
            "features": f,
            "profile_60s": [
                {"t_s": int(t), "mean": A._r(row["mean"]), "min": A._r(row["min"]), "max": A._r(row["max"])}
                for t, row in prof.iterrows()
            ],
        }

    def get_timeseries(self, tags: list, start_s: int, end_s: int, step_s: int = 60) -> dict:
        if not tags or len(tags) > 6:
            raise ValueError("provide 1-6 tags")
        tags = [self._tag(t) for t in tags]
        start_s, end_s = int(start_s), int(end_s)
        if start_s > end_s:
            start_s, end_s = end_s, start_s
        w = A.window(self.df, start_s, end_s)
        step_s = int(step_s)
        if step_s <= A.SAMPLE_S:
            w = w.iloc[-120:] if len(w) > 120 else w
            return {
                "case_id": self.case_id,
                "mode": "raw 5 s samples" + (" (truncated to last 120 rows)" if len(w) == 120 else ""),
                "columns": ["t_s"] + tags,
                "rows": [[int(t)] + [A._r(v) for v in row] for t, row in zip(w.index, w[tags].to_numpy())],
            }
        nb = (end_s - start_s) // step_s + 1
        if nb > 120:
            raise ValueError(f"too many buckets ({nb}); increase step_s or narrow the window")
        out = {"case_id": self.case_id, "mode": f"{step_s}s buckets: [mean, min, max]", "series": {}}
        for t in tags:
            bk = A.bucket(w[t], step_s)
            out["series"][t] = [[int(ts), A._r(r_["mean"]), A._r(r_["min"]), A._r(r_["max"])] for ts, r_ in bk.iterrows()]
        out["meta"] = [self._meta(t) for t in tags]
        return out

    def lagged_correlation(self, tag_a: str, tag_b: str, start_s: int = WINDOW_START, end_s: int = WINDOW_END,
                           max_lag_s: int = 120, use_diff: bool = True) -> dict:
        tag_a, tag_b = self._tag(tag_a), self._tag(tag_b)
        w = A.window(self.df, int(start_s), int(end_s))
        res = A.lagged_corr(w[tag_a], w[tag_b], int(max_lag_s), use_diff=bool(use_diff))
        return {"case_id": self.case_id, "tag_a": tag_a, "tag_b": tag_b, "window_s": [int(start_s), int(end_s)], **res}

    def compare_tags(self, tag_a: str, tag_b: str, **a) -> dict:
        tag_a, tag_b = self._tag(tag_a), self._tag(tag_b)
        b, r = self._windows(a)
        sa, sb = self.df[tag_a], self.df[tag_b]

        def corr(lo, hi, diff):
            x, y = A.window(sa.to_frame(), lo, hi)[tag_a], A.window(sb.to_frame(), lo, hi)[tag_b]
            if diff:
                x, y = x.diff().dropna(), y.diff().dropna()
            if x.std() == 0 or y.std() == 0:
                return "undefined (one series constant)"
            return A._r(float(x.corr(y)), 3)

        diff = (sa - sb).rename("a_minus_b")
        f = A.tag_features(diff, b, r)
        return {
            "case_id": self.case_id,
            "tag_a": self._meta(tag_a),
            "tag_b": self._meta(tag_b),
            "level_corr_baseline": corr(*b, False),
            "level_corr_recent": corr(*r, False),
            "diff_corr_baseline": corr(*b, True),
            "diff_corr_recent": corr(*r, True),
            "difference_a_minus_b": {k: f.get(k) for k in (
                "baseline_median", "recent_mean", "last_value", "shift_in_baseline_sd",
                "sustained_departure_from_baseline", "change_point")},
        }

    # ---------------------------------------------------------------- dispatch
    def call(self, name: str, args: dict) -> str:
        fn = getattr(self, name)
        return json.dumps(fn(**args), default=str)
