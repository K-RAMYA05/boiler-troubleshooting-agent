#!/usr/bin/env python3
"""Run N independent sessions per case (default 3 x 10 = 30) and write the results.

Each session is a fresh conversation with the same configuration. Existing session
files are never overwritten (no replacement runs) unless --force is given.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

from dotenv import load_dotenv

from boiler_agent.agent import AgentConfig, InfraStop, dumps, make_client, run_case
from boiler_agent.data import DEFAULT_DATA_DIR, load
from report import build_report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default="all", help="comma-separated case ids, or 'all'")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--workers", type=int, default=5, help="sessions run concurrently")
    ap.add_argument("--out", default="results")
    ap.add_argument("--data", default=DEFAULT_DATA_DIR)
    ap.add_argument("--model", default=AgentConfig.model)
    ap.add_argument("--effort", default=AgentConfig.effort)
    ap.add_argument("--rpm", type=float, default=0, help="max model requests per minute (free tiers)")
    ap.add_argument("--fallbacks", action="store_true", help="enable server-side refusal fallback (Sonnet/Opus only)")
    ap.add_argument("--force", action="store_true", help="overwrite existing session files")
    args = ap.parse_args()

    load_dotenv()  # optional .env with ANTHROPIC_API_KEY (git-ignored, never committed)
    pack = load(args.data)
    cases = list(pack.cases["case_id"]) if args.cases == "all" else args.cases.split(",")
    cfg = AgentConfig(model=args.model, effort=args.effort, server_fallbacks=args.fallbacks, rpm=args.rpm)
    client = make_client(cfg)  # credentials from the environment / .env / `ant auth login`; never stored here
    sess_dir = os.path.join(args.out, "sessions")
    os.makedirs(sess_dir, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        f.write(dumps({"agent_config": cfg.to_dict(), "trials": args.trials, "cases": cases}))

    jobs = []
    for trial in range(1, args.trials + 1):
        for cid in cases:
            path = os.path.join(sess_dir, f"{cid}_trial{trial}.json")
            if os.path.exists(path) and not args.force:
                print(f"skip {cid} trial {trial}: {path} exists (use --force to overwrite)")
                continue
            jobs.append((cid, trial, path))

    import threading
    stop = threading.Event()

    def work(job):
        cid, trial, path = job
        if stop.is_set():
            return cid, trial, "not started (run stopped)", 0, 0
        try:
            session, result = run_case(pack, client, cid, cfg)
        except InfraStop as e:
            # Account failure mid-session (no credits / credentials): an infrastructure abort, not a trial result.
            # The partial log is kept under aborted/ for transparency; the trial is run again later.
            stop.set()
            os.makedirs(os.path.join(args.out, "aborted"), exist_ok=True)
            ap_ = os.path.join(args.out, "aborted", f"{cid}_trial{trial}_{time.strftime('%Y%m%dT%H%M%S')}.json")
            with open(ap_, "w") as f:
                f.write(dumps({"case_id": cid, "trial": trial, "status": "aborted_infra", "error": str(e)}))
            return cid, trial, f"ABORTED: {e}"[:200], 0, 0
        rec = {"case_id": cid, "trial": trial, **result, **session.to_record(),
               "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with open(path, "w") as f:
            f.write(dumps(rec))
        return cid, trial, result["status"], session.tool_calls, result["duration_s"]

    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in cf.as_completed([ex.submit(work, j) for j in jobs]):
            try:
                cid, trial, status, n, dur = fut.result()
                print(f"{cid} trial {trial}: {status} ({n} tool calls, {dur}s)", flush=True)
            except Exception as e:  # keep going; a crashed session is reported by build_report as missing
                print(f"session crashed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)

    if stop.is_set():
        print("\nRun stopped by an account problem (credits/credentials). Fix it and re-run the same command; "
              "finished sessions are kept and skipped.", flush=True)
    build_report(args.out)
    print(f"wrote {args.out}/RESULTS.md and {args.out}/results.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
