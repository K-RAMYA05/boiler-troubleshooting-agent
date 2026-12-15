#!/usr/bin/env python3
"""Build results/RESULTS.md and results/results.jsonl from the per-session JSON logs."""
from __future__ import annotations

import glob
import json
import os
import re
import sys

REF = re.compile(r"\bT(\d+)\b")
MAX_EVIDENCE_CHARS = 2500


def _session_files(out_dir: str) -> list[str]:
    def key(p):
        m = re.search(r"([A-Za-z0-9]+)_trial(\d+)\.json$", p)
        return (m.group(1), int(m.group(2))) if m else (p, 0)
    return sorted(glob.glob(os.path.join(out_dir, "sessions", "*_trial*.json")), key=key)


def cited_evidence(rec: dict) -> list[dict]:
    text = rec.get("final_answer") or ""
    cited = {f"T{n}" for n in REF.findall(text)}
    calls = [e for e in rec.get("events", []) if e["type"] == "tool_call"]
    return [{"ref": e["ref"], "tool": e["name"], "input": e["input"], "output": e["output"]}
            for e in calls if e["ref"] in cited]


def build_report(out_dir: str = "results") -> None:
    files = _session_files(out_dir)
    cfg_path = os.path.join(out_dir, "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    rows, md = [], []
    for p in files:
        rec = json.load(open(p))
        ev = cited_evidence(rec)
        status = rec["status"]
        if status == "completed" and not (rec.get("final_answer") or "").strip():
            status = "failed: no final answer"  # model ended its turn without answer text
        rows.append({
            "case_id": rec["case_id"], "trial": rec["trial"], "unit": rec["unit"], "status": status,
            "final_answer": rec.get("final_answer"), "cited_evidence": ev,
            "tool_calls_total": rec.get("tool_calls"), "duration_s": rec.get("duration_s"),
            "usage": rec.get("usage"), "fallback_used": rec.get("fallback_used"),
            "session_log": os.path.relpath(p, out_dir),
        })

    with open(os.path.join(out_dir, "results.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    md.append("# Boiler troubleshooting agent — assessment results\n")
    if cfg:
        md.append(f"Configuration: `{json.dumps(cfg.get('agent_config'))}`; trials per case: {cfg.get('trials')}.\n")
    md.append(f"Sessions recorded: **{len(rows)}**. Every session is included, whatever its status. "
              "Full transcripts (every tool call with its input and output, thinking summaries, token usage) "
              "are in `sessions/<case>_trial<n>.json`.\n")
    md.append("| Case | Trial | Status | Category | Tool calls | Duration (s) |\n|---|---|---|---|---|---|")
    for r in rows:
        cat = re.search(r"\*\*Category:\*\*\s*(.+)", r["final_answer"] or "")
        md.append(f"| {r['case_id']} | {r['trial']} | {r['status']} | {cat.group(1).strip() if cat else '—'} "
                  f"| {r['tool_calls_total']} | {r['duration_s']} |")
    md.append("")
    ans_dir = os.path.join(out_dir, "answers")
    os.makedirs(ans_dir, exist_ok=True)
    for r in rows:
        sec = [f"# {r['case_id']} — trial {r['trial']} ({r['unit']})\n",
               f"Status: `{r['status']}` · tool calls: {r['tool_calls_total']} · log: `{r['session_log']}`\n",
               r["final_answer"] or "_No final answer produced (see session log)._"]
        if r["cited_evidence"]:
            sec.append("\n<details><summary>Cited tool outputs</summary>\n")
            for e in r["cited_evidence"]:
                out = e["output"]
                if len(out) > MAX_EVIDENCE_CHARS:
                    out = out[:MAX_EVIDENCE_CHARS] + " …(truncated; full output in session log)"
                sec.append(f"**{e['ref']}** `{e['tool']}({json.dumps(e['input'])})`\n\n```json\n{out}\n```\n")
            sec.append("</details>\n")
        md.append("\n---\n")
        md.extend(sec)
        # one small file per session, so each answer renders on its own (RESULTS.md is large)
        with open(os.path.join(ans_dir, f"{r['case_id']}_trial{r['trial']}.md"), "w") as f:
            f.write("\n".join(sec))
    with open(os.path.join(out_dir, "RESULTS.md"), "w") as f:
        f.write("\n".join(md))


if __name__ == "__main__":
    build_report(sys.argv[1] if len(sys.argv) > 1 else "results")
