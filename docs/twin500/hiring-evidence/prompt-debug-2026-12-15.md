# Hiring Prompt Debug & Ablation Analysis (2026-12-15)

Controlled prompt-assembly check and CPU (`float32`, `T=0`, `enable_thinking=False`) ablation suite comparing **Qwen3.5-9B Base** vs. **FT64-answer-only** (`qwen3.5-9b-twin500-ft64-answer-only`). Raw JSON outputs are saved in [analysis/hiring_ablation_results.json](analysis/hiring_ablation_results.json).

## 1. Prompt Assembly Verification (`PID=1`, `hiring_algorithms`)

- `system_prompt` length: 474 chars; `user_prompt` length: 150,788 chars.
- All four job descriptions appear intact before `### Format Instructions:`:
  - `Telemarketer`: offset `136170`
  - `Garment Manufacturer`: offset `138081`
  - `Museum Curator`: offset `140027`
  - `Motorcycle Mechanic`: offset `142136`
- Conclusion: Neither prompt truncation nor regex/JSON parsing is causing the flat scores.

## 2. Ablation Matrix (`T=0`, `enable_thinking=False`)

| Test | Input Tokens | `ft64-answer-only` | `Base 9B` |
|---|---:|---|---|
| **T1: Full Profile + All 4 Jobs** (saved `PID=1`) | ~37k | Q19–Q22 all `[6]*8` (999/999 same-jobs; 995/999 flat-16) | Q19–Q22 all `[5]*8` (441/526 same-jobs, 217/526 flat-16; some PIDs e.g. `PID=34` vary) |
| **T2: No Profile + All 4 Jobs** | 2,337 | Q1–Q4 all `6` (32/32 identical) | Differentiates jobs (`[6]*8`, `[5]*8`, `[7]*8`, `[6]*8`), flat within each job |
| **T3a: No Profile + Single Job (Museum Curator)** | 734 | `[7, 7, 7, 7, 7, 7, 7, 7]` | `[6, 6, 6, 6, 6, 6, 6, 6]` |
| **T3b: No Profile + Single Job (Motorcycle Mechanic)** | 723 | `[7, 7, 7, 7, 7, 7, 7, 7]` | `[6, 6, 5, 5, 5, 5, 5, 4]` |
| **T5a: Art History Prof (Twin-500 Matrix format)** | 1,319 | Curator `[7]*8` / Mechanic `[1]*8` | Curator `[7, 7, 6, 6, 5, 5, 6, 4]` / Mechanic `[1, 1, 2, 2, 2, 2, 2, 1]` |
| **T5b: Art History Prof (Expanded 8-slot array)** | 1,399 | Curator `[7]*8` / Mechanic `[1]*8` | — |
| **T5c: Art History Prof (Keyed statement JSON)** | 1,306 | Curator all `7` / Mechanic all `1` | Curator `[7, 7, 6, 6, 5, 6, 6, 5]` / Mechanic `[1, 1, 2, 2, 2, 2, 2, 2]` |

## 3. Root Cause Summary

1. **Fine-tuning (`answer-only` SFT) strongly amplifies within-block repetition collapse**: SFT training (`train_64_full_compact.jsonl`) supervises plain-text `Answer:` lines containing long runs of identical scale responses (e.g., 21 consecutive `1-Not at all 0` items), with zero JSON Matrix examples. At `T=0`, the FT adapter collapses even on a single 723-token job (`T3b`) and even when all 8 statements are explicitly named as JSON keys (`T5c`), whereas Base 9B differentiates both across jobs and across items within a job.
2. **Matrix array autoregressive format (`[Masked, ] * 8`) induces copying in Base 9B under multi-job / long-context decoding**: Base 9B differentiates items in `T3b`, `T5a`, and `T5c`, but collapses within each 8-element array when generating 4 jobs sequentially (`T2`) and loses across-job differentiation for many participants when preceded by the ~140k-char profile (`T1`).
