# Boiler troubleshooting agent

An LLM agent that answers, for each case, *"What happened to this unit, and what is the most likely
explanation?"* from the bundled telemetry, tag, equipment and process-graph data. It runs on Google's
`gemini-4-hydrogen` through a hand-written tool loop; a Claude backend (Anthropic Messages API) is
included and uses the same tools, prompt, logging and report. Each tool runs on the local data pack.

## Setup

Requires Python 3.10+.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Credentials (none are stored in this repo): export the key, or put it in a git-ignored `.env` file.

```bash
GEMINI_API_KEY=...        # Google AI Studio key on a billing-enabled project (free tier allows 20 requests/day)
ANTHROPIC_API_KEY=...     # only for the Claude backend (--model claude-...), or use `ant auth login`
```

## Run the assessment (30 sessions)

```bash
python run_assessment.py             # 10 cases x 3 trials, 5 sessions in parallel
```

This writes:

| File | Contents |
|---|---|
| `results/RESULTS.md` | A summary table, then for each of the 30 sessions the case ID, trial number, final answer and the tool outputs it cites |
| `results/results.jsonl` | The same content as JSON lines, one per session |
| `results/sessions/<case>_trial<n>.json` | The full session log: every tool call with its input and output, thinking summaries, token usage and the raw API transcript |
| `results/config.json` | The exact configuration of the run |

Every session is a fresh conversation. Existing session files are never overwritten (`--force` overrides
this), so a failed or inconclusive run is kept and reported, not replaced.
If the account itself fails mid-session (billing/credits, credentials, daily quota), the run stops: no
answer was produced, so the partial log goes to `results/aborted/` (kept for transparency) and that trial
runs again, from a fresh session, when the same command is re-run. Rate limits and overloads are retried.
Other options: `--cases B01,B12`, `--trials 1`, `--workers 3`, `--out <dir>`.

Single session, or one neutral follow-up question inside an existing session:

```bash
python run_case.py B01 --verbose --save /tmp/b01.json
python run_case.py --resume results/sessions/B01_trial1.json --followup "Which signal moved first, and when?"
```

`--resume` reloads the stored API transcript, so the follow-up continues the same session. It is appended to
that session's log under `followups`.

## Model and configuration

The exact configuration of a run is written to `results/config.json`.

| Setting | Value |
|---|---|
| Model | `gemini-4-hydrogen` (Gemini API, `google-genai` SDK) |
| Thinking | `thinking_level: high`, with thought summaries kept in the session log |
| Max output | 64000 tokens per response |
| Tool calling | function calling, mode `AUTO`; automatic execution off (the loop runs tools itself and logs them); several calls per turn allowed |
| Tool-round cap | 30. At the cap the agent must answer with the evidence it has. |
| Sampling | API defaults, so runs are not deterministic |
| Retries | 429/5xx retried with exponential backoff; account problems stop the run (see above) |
| Caching | implicit context caching (automatic on Gemini) |
| Sessions in parallel | 5 (`--workers`) |

Claude backend (`--model claude-opus-5-5`, `claude-sonnet-5-5` or `claude-haiku-5-5`): adaptive thinking
with summaries, `effort: high`, streamed responses, prompt caching, optional server-side refusal fallback
(`--fallbacks`).

## Design

```
boiler_agent/
  data.py       loads the CSVs
  analytics.py  generic time-series diagnostics (no case knowledge)
  tools.py      six tools, bound to one case per session
  prompts.py    system prompt: CFB process knowledge, troubleshooting method, answer format
  agent.py      the tool loop and session logging
  checks.py     answer checks run before a final answer is accepted
tests/          unit tests (no network)
run_assessment.py, run_case.py, report.py
```

**Tools.** Each session can only see the telemetry of its own case.

| Tool | Purpose |
|---|---|
| `get_unit_context` | Unit metadata, its tags, and the upstream and downstream edges of the process graph (stream family, recirculation flag) |
| `scan_case` | Screens all 30 tags. For each: shift from baseline, time of sustained departure, mean-shift change point, frozen-value check against the tag's own normal hold length, change in noise level, spikes |
| `inspect_tag` | Full diagnostics for one tag, plus a 60 s profile of the whole window |
| `get_timeseries` | Raw 5 s samples or bucketed mean/min/max for up to 6 tags |
| `lagged_correlation` | Coupling between two tags and which one leads, using cross-correlation of differenced series |
| `compare_tags` | Behaviour of redundant or coupled tag pairs: correlation in the baseline vs the recent window, and level shift and change point of their difference |

**Method in the prompt.**
1. Get the unit's context and screen the case.
2. Characterise the event: its pattern, onset time, size in engineering units, and whether it is still present at t=0.
3. Decide whether it is a measurement fault or a process change, by checking it against redundant and physically coupled signals.
4. For a process event, trace the source along edges that exist in the process graph, using onset order and lead/lag.
5. Give the answer in a fixed format: what happened, explanation, category, source chain, confidence, an evidence table citing tool references (`[T3]`), alternatives ruled out, and evidence gaps.

The prompt tells the agent to answer "normal operation" or "inconclusive" when the data does not
support a diagnosis, rather than guess.

**Verifiability.** Each tool result starts with a reference (`[T1]`, `[T2]`, …), and the final answer cites
these references. `RESULTS.md` prints the cited outputs under each answer, and the session JSON holds every call.

**Integrity.** Nothing in the code or prompts is specific to a case. There are no case IDs, expected
answers or per-case hints. The original Kaggle recording was not used. The analytics are generic
statistics that run the same way on every tag of every case.

## Limitations

- The baseline is the first ~10 minutes of each 40-minute window. If an event started earlier, the agent
  has to notice that from the profile, and it can move the baseline and recent windows.
- Plant variables drift slowly, so the scan's scores flag many tags. They are for triage only, and the prompt
  says so.
- Superheaters, the chimney and the boundaries have no instruments. A source chain that passes through
  them is inferred from the units on either side, and the answer says when this is the case.

## Results of the submitted run

Run on 2026-12-14 with `python run_assessment.py --model gemini-4-hydrogen --workers 5` (configuration in
`results/config.json`). All 30 sessions are in `results/`. None were replaced or re-run.

- **30 of 30** sessions ran to the end, and **29** produced a final answer.
- **B24, trial 3** produced no answer, so count it as failed. Partway through, the model emitted garbled
  text (`.');` repeated), and then ended its turn with only a thought block and no answer text. Its full log is
  in `results/sessions/B24_trial3.json`.
- Each session made 18–49 tool calls and took 34–118 s. The run used about 8.65M prompt tokens (6.43M of
  them served from the implicit cache), 0.09M output tokens and 0.30M thinking tokens. At list prices that
  is roughly $7.

The table below is the agent's own conclusion for each session, not a grade. There is no answer key here.

| Case | Unit | Category given in trials 1 / 2 / 3 | Agreement across trials |
|---|---|---|---|
| B01 | economizer | normal operation / normal operation / normal operation | consistent |
| B12 | economizer | propagated disturbance, from the furnace via the cyclones (all three) | consistent |
| B15 | steam_outlet | propagated disturbance from the steam drum (all three) | consistent |
| B21 | economizer | propagated left/right maldistribution; trials 2 and 3 name a secondary-air surge | mostly consistent |
| B22 | steam_outlet | propagated disturbance from the primary desuperheater (all three) | consistent |
| B23 | induced_draft_fan | propagated disturbance from the furnace chamber (all three) | consistent |
| B24 | induced_draft_fan | local fan fault / propagated upstream disturbance / no answer | inconsistent |
| B25 | induced_draft_fan | propagated disturbance from the furnace (all three) | consistent |
| B26 | cyclone_separator_right | propagated disturbance from the right side of the lower hearth (all three) | consistent |
| B27 | primary_desuperheater | stuck valve / normal operation / propagated disturbance | inconsistent |

Known issue in the submitted code: the loop treated a turn with no tool call and no text as a finished
session. That is how B24 trial 3 came to end without an answer. It is fixed on the `fix/answer-validation`
branch (see below). The results above were produced by the code on `main`, and none were re-run.

## Answer checks (added after the submitted run)

Before a session accepts a final answer, two deterministic checks now run. Each one re-prompts the model
at most once:

| Check | What happens |
|---|---|
| No answer text, as in B24 trial 3 | The agent is asked once for its final answer. If the reply is still empty, the session fails with `failed: no final answer`. |
| Source chain leaves the process graph, as in B24 and B27 | `boiler_agent/checks.py` parses the chain. Each link must follow a directed edge in `process_edges.csv` (back edges count, and parallel units may be written as `A & B`). Any broken links are sent back to the agent with a request to revise. A chain that is still invalid after one retry is accepted, and its `chain_violations` are recorded in the result. |

Run the tests with `python -m unittest discover -s tests -t .`. They need no network and no credentials:
the checker runs on the real plant edges, and both agent loops run against fake API clients.
