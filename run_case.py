#!/usr/bin/env python3
"""Run one interactive session for a case, or ask a follow-up in an existing session.

  python run_case.py B01                       # new session, prints the final answer
  python run_case.py B01 --save out.json       # ... and saves the session log
  python run_case.py --resume results/sessions/B01_trial1.json --followup "Which tag moved first?"
"""
from __future__ import annotations

import argparse
import json
import sys

from dotenv import load_dotenv

from boiler_agent.agent import AgentConfig, InfraStop, dumps, make_client, resume, run_case
from boiler_agent.data import DEFAULT_DATA_DIR, load


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case_id", nargs="?")
    ap.add_argument("--resume", help="session JSON to continue (same session)")
    ap.add_argument("--followup", help="follow-up question for the resumed session")
    ap.add_argument("--save", help="where to write the session JSON (default: overwrite --resume file)")
    ap.add_argument("--data", default=DEFAULT_DATA_DIR)
    ap.add_argument("--model", default=AgentConfig.model)
    ap.add_argument("--effort", default=AgentConfig.effort)
    ap.add_argument("--rpm", type=float, default=0, help="max model requests per minute (free tiers)")
    ap.add_argument("--verbose", action="store_true", help="print tool calls and thinking summaries")
    args = ap.parse_args()

    load_dotenv()  # optional .env with ANTHROPIC_API_KEY (git-ignored, never committed)
    pack = load(args.data)
    if args.resume:
        if not args.followup:
            ap.error("--resume needs --followup")
        with open(args.resume) as f:
            rec = json.load(f)
        client = make_client(AgentConfig(model=rec["config"]["model"]))
        s = resume(pack, client, rec)
        n_before = len(s.events)
        result = s.ask(args.followup)
        out = {**rec, **s.to_record(), "followups": rec.get("followups", []) + [
            {"question": args.followup, **result}]}
        path = args.save or args.resume
        new_events = s.events[n_before:]
    else:
        if not args.case_id:
            ap.error("case_id required")
        cfg = AgentConfig(model=args.model, effort=args.effort, rpm=args.rpm)
        client = make_client(cfg)
        s, result = run_case(pack, client, args.case_id, cfg)
        out = {"case_id": args.case_id, "trial": None, **result, **s.to_record()}
        path = args.save
        new_events = s.events

    if args.verbose:
        for e in new_events:
            if e["type"] == "tool_call":
                print(f"\n--- {e['ref']} {e['name']}({json.dumps(e['input'])})\n{e['output'][:1500]}")
            elif e["type"] == "thinking_summary":
                print(f"\n[thinking] {e['text'][:800]}")
    print("\n" + "=" * 80)
    print(f"status: {result['status']}   tool calls: {s.tool_calls}")
    print(result.get("final_answer") or result.get("error") or "(no answer)")
    if path:
        with open(path, "w") as f:
            f.write(dumps(out))
        print(f"\nsaved {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except InfraStop as e:
        print(f"STOPPED (account problem, nothing recorded): {e}", file=sys.stderr)
        raise SystemExit(2)
