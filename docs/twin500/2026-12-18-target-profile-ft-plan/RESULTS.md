# Arm 1 (`FT-64-target`, Answer-Only) + Diagnostic A + Downstream 4-Study `T=0` Results

## 1. Training Summary (`FT-64-target`, Answer-Only)
- **Adapter**: `/home/cthou/NAS2/cthou/llm/models/adapters/qwen3.5-9b-twin500-ft64-target-answer-only` (base: `Qwen3.5-9B`)
- **Dataset**: `ref/twin500_sd/finetune/train_64_target_full_compact.jsonl` (`N=64`, stratified across the 4 downstream studies, `seq_tokens <= 70000`, zero Mega-Study leakage) + `val_8_full_compact.jsonl` (`N=8`)
- **Config**: 48 steps (3 epochs), `TWIN500_ANSWER_ONLY=1`, bf16, LoRA `r=16 / alpha=16 / dropout=0.0`, `bs=1`, `grad_accum=4`, `lr=2e-4`, `max_seq_len=70000`, `seed=42`
- **Training Metrics (A6000)**: Runtime `173.72m`, peak allocated VRAM `33.46 GB`, `train_loss = 0.2514`, `eval_loss: 0.277` (epoch 1) → `0.2705` (epoch 3)

## 2. Diagnostic A: Profile-NLL (`stratified_128`, `n = 64 seen_64 + 64 unseen`)
Source: `profile_nll_diag_a_summary.csv`

| Model | `seen_64` Answer NLL (mean ± SD) | `unseen` Answer NLL (mean ± SD) | `seen_64` Non-answer NLL | `unseen` Non-answer NLL |
| --- | ---: | ---: | ---: | ---: |
| `Base` | `0.29372 ± 0.05128` | `0.29736 ± 0.03955` | `0.00279 ± 0.00080` | `0.00265 ± 0.00067` |
| `FT-64-disjoint` | `0.24884 ± 0.04945` | `0.25155 ± 0.03763` | `0.00412 ± 0.00048` | `0.00408 ± 0.00045` |
| **`FT-64-target`** | **`0.23508 ± 0.04621`** | `0.25032 ± 0.03825` | `0.00403 ± 0.00057` | `0.00405 ± 0.00051` |

### Paired Delta Tests (`seen_64` vs `unseen`)

| Region | Contrast | `seen_64` Δ | `unseen` Δ | Diff-in-Diff (`seen − unseen`) | Welch `t` (`p`) | MWU `p` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `answer` | `FT-64-target − Base` | `-0.05864` | `-0.04704` | **`-0.01159`** | `-8.311` (`1.40e-13`) | `2.04e-12` |
| `answer` | `FT-64-disjoint − Base` | `-0.04488` | `-0.04581` | `+0.00093` | `+0.739` (`0.461`) | `0.444` |
| **`answer`** | **`FT-64-target − FT-64-disjoint`** | **`-0.01376`** | `-0.00123` | **`-0.01252`** | **`-17.232` (`6.98e-32`)** | **`3.98e-22`** |
| `nonanswer` | `FT-64-target − Base` | `+0.00124` | `+0.00139` | `-0.00015` | `-1.205` (`0.231`) | `0.240` |
| `nonanswer` | `FT-64-disjoint − Base` | `+0.00134` | `+0.00143` | `-0.00009` | `-0.772` (`0.441`) | `0.531` |
| `nonanswer` | `FT-64-target − FT-64-disjoint` | `-0.00009` | `-0.00004` | `-0.00005` | `-1.818` (`0.071`) | `0.056` |

- `FT-64-target` shows strong person-specific adaptation/memorization on `seen_64` answer tokens (`DiD = -0.01252`, `p = 6.98e-32`) with null difference on `unseen` (`-0.00123`) and null DiD across all `nonanswer` controls.

## 3. Downstream 4-Study `T=0` Evaluation (`400` slots, `358` unique PIDs, `48` outcomes)
Runs compared (`enable_thinking=false`, `T=0.0`, `max_model_len=65536`):
- `Base`: `qwen35-9b-t0-nothink`
- `FT-64-disjoint`: `qwen35-9b-ft64-answer-only-t0-nothink`
- `FT-64-target`: `qwen35-9b-ft64-target-answer-only-t0-nothink`

### Overall Cross-Study (`downstream_overall_comparison.csv`)

| Study (outcomes) | `Base` (`sd_ratio` / `r`) | `FT-64-disjoint` (`sd_ratio` / `r`) | `FT-64-target` (`sd_ratio` / `r`) | Notes (`FT-64-target` status) |
| --- | ---: | ---: | ---: | --- |
| `hiring_algorithms` (40) | `0.7985` / `0.0848` | `0.3683` / `0.0983` | `0.7030` / `0.1210` | `strict: 100` |
| `preference_redistribution` (6) | `1.0082` / `0.3065` | `0.7622` / `0.3127` | `0.9417` / `0.4145` | `strict: 100` |
| `privacy` (1) | `1.1450` / `0.3961` | `1.3757` / `0.4957` | `1.2122` / `0.6091` | `strict: 100` |
| `targeting_fairness` (1) | `1.8956` / `0.3690` | `0.6453` / `0.2724` | `0.9396` / `0.2262` | `strict: 96, error: 4` (all 4 errors in `unseen_294`: PIDs `65, 287, 684, 710`) |
| **OVERALL_48** | **`0.8548` / `0.1249`** | **`0.4443` / `0.1370`** | **`0.7484` / `0.1700`** | |

### Planned Subset Split: `seen_64` vs `unseen_294` (`downstream_seen_vs_unseen.csv`, `48` outcomes)

| Model | `seen_64` (`sd_ratio` / `r` / `MAE`) | `unseen_294` (`sd_ratio` / `r` / `MAE`) | `seen_64 − unseen_294` (`Δsd_ratio` / `Δr`) |
| --- | ---: | ---: | ---: |
| `Base` | `0.9327` / `-0.0472` / `1.5578` | `0.8402` / `0.1713` / `1.3703` | `+0.0925` / `-0.2185` |
| `FT-64-disjoint` | `0.5029` / `0.0523` / `1.4523` | `0.4261` / `0.1616` / `1.4048` | `+0.0768` / `-0.1093` |
| **`FT-64-target`** | **`0.9445` / `0.1644` / `1.5881`** | **`0.7027` / `0.1734` / `1.4418`** | **`+0.2418` / `-0.0091`** |

- **Target-specific DiD (`FT-64-target` vs `FT-64-disjoint`)**: **`+0.1650`** on `mean_sd_ratio` and **`+0.1002`** on `mean_r`.
- **`seen_64` per-study (`FT-64-disjoint` → `FT-64-target`)**: `hiring_algorithms` (`0.4908 / +0.0020` → `0.9550 / +0.1142`), `preference_redistribution` (`0.3734 / 0.3296` → `0.7250 / 0.4515`), `privacy` (`1.4933 / 0.5582` → `1.3410 / 0.6718`), `targeting_fairness` (`0.7727 / 0.4507` → `1.4438 / -0.0586`).
- **Flagged general difference on `unseen_294`**: Even on `unseen_294` (where Diagnostic A answer NLL matched `FT-64-disjoint`), `FT-64-target` mitigates the `FT-64-disjoint` variance collapse (`sd_ratio = 0.7027` vs `0.4261`), indicating both a general training-batch/run difference and a target-specific `seen_64` gain; interpret target-specific effects primarily via DiD.
