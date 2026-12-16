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
| `results/answers/<case>_trial<n>.md` | The same per-session answer and cited outputs, one small file per session |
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

## All 30 sessions

One row per session. **Explanation** is the first part of the agent's "Most likely explanation". Each link
opens that session's full answer with the tool outputs it cites. The complete tool-call log is in
`results/sessions/`.

| Case | Trial | Unit | Status | Category | Confidence | Explanation (shortened) | Full answer |
|---|---|---|---|---|---|---|---|
| B01 | 1 | economizer | completed | normal operation (no abnormal event) | high | Normal operation (no abnormal event). The high heuristic anomaly scores on `TE_8319A` (`35.1`) and `TE_8319B` (`20.9`) are artifacts of unusually low … | [answer](results/answers/B01_trial1.md) |
| B01 | 2 | economizer | completed | normal operation (no abnormal event) | high | Normal boiler operation with minor combustion/heat-load cycling (`~15–20 min` period) propagating gently through the furnace and economizer. … | [answer](results/answers/B01_trial2.md) |
| B01 | 3 | economizer | completed | normal operation (no abnormal event) | high | Normal boiler operation with slow plant-wide load/combustion variation. `TE_8319A` and `TE_8319B` scored high in `scan_case` (`35.1` and `20.9` … | [answer](results/answers/B01_trial3.md) |
| B12 | 1 | economizer | completed | disturbance propagated from another unit | high | A major combustion and gas/solids flow-maldistribution disturbance propagated downstream along the `air_gas` flue-gas path from the furnace hearth … | [answer](results/answers/B12_trial1.md) |
| B12 | 2 | economizer | completed | disturbance propagated from another unit | high | A real process disturbance propagated downstream along the `air_gas` path from the lower hearth and upper furnace—specifically a … | [answer](results/answers/B12_trial2.md) |
| B12 | 3 | economizer | completed | disturbance propagated from another unit | high | A real process disturbance propagated downstream along the flue-gas path from the furnace (`equipment/furnace_lower_hearth` → … | [answer](results/answers/B12_trial3.md) |
| B15 | 1 | steam_outlet | completed | disturbance propagated from another unit | high | A `water_steam` process disturbance originating at or upstream of `equipment/steam_drum` (drum pressure `PTCA_8322A` ramping `+0.653 kPa` at `-525` … | [answer](results/answers/B15_trial1.md) |
| B15 | 2 | steam_outlet | completed | disturbance propagated from another unit | high | A real `water_steam`-side process disturbance originated at or upstream of `equipment/steam_drum` (`PTCA_8322A` stepped up at `-525 s`) and … | [answer](results/answers/B15_trial2.md) |
| B15 | 3 | steam_outlet | completed | disturbance propagated from another unit | medium | A real process disturbance propagated downstream along the `water_steam` path from `equipment/steam_drum` (`PTCA_8322A` step-up at `-530 s`) through … | [answer](results/answers/B15_trial3.md) |
| B21 | 1 | economizer | completed | disturbance propagated from another unit | high | A severe left-right combustion and flue-gas maldistribution propagated downstream along the `air_gas` path after a `+60%` surge in secondary air flow … | [answer](results/answers/B21_trial1.md) |
| B21 | 2 | economizer | completed | disturbance propagated from another unit | high | A sharp +65% surge in secondary air flow at `equipment/secondary_fan` caused severe lateral combustion/gas-flow maldistribution in … | [answer](results/answers/B21_trial2.md) |
| B21 | 3 | economizer | completed | disturbance propagated from another unit | high | A severe left–right flue-gas and combustion maldistribution propagated from an upstream secondary-air surge (`equipment/secondary_fan` at `-415 s`), … | [answer](results/answers/B21_trial3.md) |
| B22 | 1 | steam_outlet | completed | disturbance propagated from another unit | medium | A step/ramp change at the upstream `equipment/primary_desuperheater` (`t_s = -455` to `-400`, where regulating valve `TV_8329ZC` ramped from `13.48%` … | [answer](results/answers/B22_trial1.md) |
| B22 | 2 | steam_outlet | completed | disturbance propagated from another unit | high | A disturbance propagated downstream from `equipment/primary_desuperheater` (`TV_8329ZC` ramped open from `13.48%` to `27.288%` at `t = -455 s` to … | [answer](results/answers/B22_trial2.md) |
| B22 | 3 | steam_outlet | completed | disturbance propagated from another unit | medium | A disturbance/operating step initiated at `equipment/primary_desuperheater` (`-460 s` to `-400 s`, where `TV_8329ZC` ramped +13.81% and `YJJWSLL` … | [answer](results/answers/B22_trial3.md) |
| B23 | 1 | induced_draft_fan | completed | disturbance propagated from another unit (with concurrent … | medium | A flue-gas process disturbance originated in `equipment/furnace_chamber` at `-445` s and propagated downstream through the cyclones (`-405/-355` s) … | [answer](results/answers/B23_trial1.md) |
| B23 | 2 | induced_draft_fan | completed | disturbance propagated from another unit | high | A major upstream flue-gas disturbance originating at `equipment/furnace_chamber` (or an uninstrumented upstream input to it) propagated sequentially … | [answer](results/answers/B23_trial2.md) |
| B23 | 3 | induced_draft_fan | completed | disturbance propagated from another unit | medium | A major process disturbance in the flue-gas path originated at or upstream of `equipment/furnace_chamber` (`-445 s`) and propagated downstream along … | [answer](results/answers/B23_trial3.md) |
| B24 | 1 | induced_draft_fan | completed | local equipment/process fault at the unit | medium | A local mechanical or aerodynamic fault at `equipment/induced_draft_fan` — most plausibly impeller blade/ash-deposit shedding (causing rotor … | [answer](results/answers/B24_trial1.md) |
| B24 | 2 | induced_draft_fan | completed | disturbance propagated from another unit | medium | An upstream flue-gas path disturbance (asymmetric gas-flow shift/right-pass restriction or air in-leakage across the cyclones and upper economizer … | [answer](results/answers/B24_trial2.md) |
| B24 | 3 | induced_draft_fan | failed: no final answer | — | — | _no final answer_ | [answer](results/answers/B24_trial3.md) |
| B25 | 1 | induced_draft_fan | completed | disturbance propagated from another unit | medium | The ID fan experienced a propagated upstream combustion/flue-gas disturbance (or control turndown in response to it): upper furnace combustion … | [answer](results/answers/B25_trial1.md) |
| B25 | 2 | induced_draft_fan | completed | disturbance propagated from another unit | high | The ID fan unloaded/slowed down in response to an upstream combustion and flue-gas disturbance that originated in the furnace chamber (`-450 s`) and … | [answer](results/answers/B25_trial2.md) |
| B25 | 3 | induced_draft_fan | completed | disturbance propagated from another unit | high | An upstream combustion/flue-gas disturbance originating in `equipment/furnace_chamber` (`-450 s`) propagated through the cyclone separators and … | [answer](results/answers/B25_trial3.md) |
| B26 | 1 | cyclone_separator_right | completed | disturbance propagated from another unit | high | A real process disturbance — most likely a right-side combustion/solids surge originating in `equipment/furnace_lower_hearth` (potentially driven by … | [answer](results/answers/B26_trial1.md) |
| B26 | 2 | cyclone_separator_right | completed | disturbance propagated from another unit | high | A right-sided combustion/solids disturbance originating in the lower hearth/furnace (`SXLTCYY` surged `+348` Pa on the right hearth at `-365` s, … | [answer](results/answers/B26_trial2.md) |
| B26 | 3 | cyclone_separator_right | completed | disturbance propagated from another unit | high | A real process disturbance—not a sensor fault—originated on the right side of the lower hearth (`SXLTCYY` jumped +350 Pa at `t = -365 s`), propagated … | [answer](results/answers/B26_trial3.md) |
| B27 | 1 | primary_desuperheater | completed | local equipment/process fault at the unit (note: manual … | medium | The regulating valve `TV_8329ZC` is unresponsive—most likely mechanically stuck / actuator-frozen at `12.54%` (or left in manual mode at that fixed … | [answer](results/answers/B27_trial1.md) |
| B27 | 2 | primary_desuperheater | completed | normal operation (no abnormal event) | medium | `equipment/primary_desuperheater` experienced normal steady operation with no abnormal event initiated during the window. The small (`~0.09 t/h`) … | [answer](results/answers/B27_trial2.md) |
| B27 | 3 | primary_desuperheater | completed | disturbance propagated from another unit | high | An upstream boiler/furnace thermal and pressure disturbance lowered drum and steam-line pressure around `-1620..-1140 s`, which passively increased … | [answer](results/answers/B27_trial3.md) |

### Agreement across trials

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
branch (see below). The results above were produced by the code on `main`, and none were re-run (only `report.py` was
updated afterwards, to flag the empty answer and to write one answer file per session).

## Answer checks (added after the submitted run)

Before a session accepts a final answer, two deterministic checks now run. Each one re-prompts the model
at most once:

| Check | What happens |
|---|---|
| No answer text, as in B24 trial 3 | The agent is asked once for its final answer. If the reply is still empty, the session fails with `failed: no final answer`. |
| Source chain leaves the process graph, as in B24 and B27 | `boiler_agent/checks.py` parses the chain. Each link must follow a directed edge in `process_edges.csv` (back edges count, and parallel units may be written as `A & B`). Any broken links are sent back to the agent with a request to revise. A chain that is still invalid after one retry is accepted, and its `chain_violations` are recorded in the result. |

Run the tests with `python -m unittest discover -s tests -t .`. They need no network and no credentials:
the checker runs on the real plant edges, and both agent loops run against fake API clients.
