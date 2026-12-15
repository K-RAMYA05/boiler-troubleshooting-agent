# Boiler Troubleshooting Agent Take-home

## Data

[Kaggle boiler dataset](https://www.kaggle.com/datasets/nikitamanaenkov/time-series-of-industrial-boiler-operations) · [Paper](https://doi.org/10.1038/s41597-025-05096-4)

The bundle contains 10 cases and their telemetry, tag, equipment, and process data. In `signals.csv`, `offset_s = 0` is the query time for each `case_id`.

## 10 Questions

Use your LLM troubleshooting agent to answer each case: **What happened to this unit, and what is the most likely explanation?**

| Case | Unit to investigate |
|---|---|
| B01 | `equipment/economizer` |
| B12 | `equipment/economizer` |
| B15 | `equipment/steam_outlet` |
| B21 | `equipment/economizer` |
| B22 | `equipment/steam_outlet` |
| B23 | `equipment/induced_draft_fan` |
| B24 | `equipment/induced_draft_fan` |
| B25 | `equipment/induced_draft_fan` |
| B26 | `equipment/cyclone_separator_right` |
| B27 | `equipment/primary_desuperheater` |

## Scoring

We score the final answer: the diagnosis must be correct, its telemetry evidence verifiable, and any identified source must come with a defensible chain of units. State when evidence is insufficient. Do not look up or hard-code answers, or recover them by aligning case data with the original recording.

Run **three independent sessions** per case with the same configuration (**30 total**), with no replacement runs. There is no fixed turn count; reviewers may ask one neutral follow-up within the same session if needed. Following [Sierra τ-bench](https://github.com/sierra-research/tau-bench), report **pass¹** (successful sessions ÷ 30) and **pass³** (cases that pass all three sessions ÷ 10).
