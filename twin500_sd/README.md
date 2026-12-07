# Twin-2K-500 Standard Deviation Ratio Replication (`twin500_sd`)

在 `llme` 中重現 *Digital Twins are Funhouse Mirrors*（Twin-2K-500 Mega-Study）之 full-persona 標準差比（`SD(twins) / SD(humans)`，`numpy.std` 預設 `ddof=0`）實驗，並以本地 vLLM 服務的 `Qwen3.5-9B` 作為本地推論端點。

[19 個研究的 Figure 17 中期報告與完整彙總 CSV](../docs/twin500/2026-12-07-interim/README.md)

## 1. 上游對齊與本地轉接說明

- **Author Mega-Study repo**：固定 commit [`afe2bb933fce377ed196f441a4c12962cb55a53a`](https://github.com/TianyiPeng/Twin-2K-500-Mega-Study/tree/afe2bb933fce377ed196f441a4c12962cb55a53a)
- **Full Persona 資料**：[`LLM-Digital-Twin/Twin-2K-500`](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500/tree/f883165a3026fde855dfd448e0cd16443ab257b6/full_persona/chunks) (`full_persona/chunks/persona_chunk_001..007.parquet`)
- **Mega-Study 問卷與真人答案**：[`LLM-Digital-Twin/Twin-2K-500-Mega-Study`](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500-Mega-Study/tree/0401b715a341ac4b5f98b4424b4aecf9d29570d0/data)
- **本地轉接（Local vLLM Bridge）**：作者該版 repo 未附 `text_simulation/run_LLM_simulations.py`，且 YAML 原指向 OpenRouter。本模組直接沿用作者各子研究 `<study>_deepseek.yaml` 的 `system_instruction`、`persona_prompt_header`、`persona_question_prompt_separator`、`temperature`（`0.0`）、`max_tokens`（`16384`）與 `include_reasoning`（`false`），改以 `twin500_sd/client.py` 呼叫本地 vLLM OpenAI-compatible `/v1/chat/completions`。
- **嚴格防洩漏（Anti-Leakage）**：建構 prompt 時僅讀取 `PID` 與 `survey_text`（另記 `EmbeddedData` 條件標籤供追溯）；填入模型回覆與匯出 CSV 前會先將 `survey_json_with_human_response` 內所有題目的 `Answers` 清空，確保缺答或解析失敗時絕不回填真人答案。

## 2. 本地模型與推論設定

- **Served Model**：`qwen3.5-9b`（`/home/cthou/NAS2/cthou/llm/models/base/Qwen3.5-9B`，revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`，`bfloat16`，`quantization: none`）
- **vLLM 啟動指令**（GPU 0，因預設 `models.yaml` 的 `max_model_len=8192` 無法容納 ~37.5k input + 16,384 output，須以 `65536` 啟動）：
  ```bash
  llm serve qwen3.5-9b --gpu 0 --port 8768 --max-model-len 65536 --gpu-mem 0.8 --max-num-seqs 4
  ```
- **固定取樣與 Thinking 設定**：
  - `temperature = 0.0`
  - `max_tokens = 16384`
  - `include_reasoning = false`（問卷端不要求作答解釋）
  - `chat_template_kwargs = {"enable_thinking": false}`（整輪固定關閉 Qwen3.5 自身 `<think>`，若要另跑 thinking 版本可加 `--enable-thinking` 並另取 `--run` 名稱）
  - `seed = 42`
- **Python 環境**：`/home/cthou/NAS2/cthou/llm/envs/twin500/bin/python`（所有下載資料與執行結果均寫入 `.gitignore` 忽略的 `ref/twin500_sd/`）。

## 3. 重跑與擴展至 19 個研究指令

```bash
cd /home/cthou/NAS2/cthou/llme
PY=/home/cthou/NAS2/cthou/llm/envs/twin500/bin/python

# 1. 下載上游 repo、7 份 full_persona chunks 與單一子研究（或改 --all-studies 下載全 19 個研究）
$PY -m twin500_sd fetch --study targeting_fairness

# 2. 驗證作者已公開結果的基準值（19 研究全體 + targeting_fairness）
$PY -m twin500_sd verify-baselines --all-studies

# 3. Pre-flight：確認 PID 配對、題數、Qwen chat template token 長度與真人 CSV round-trip
$PY -m twin500_sd preflight --study targeting_fairness --golden-check

# 4. 執行本地 Qwen 推論（支援 SQLite + JSONL 斷點續跑；加 --limit N 可先試跑）
$PY -m twin500_sd run --run qwen35-9b-t0-nothink --study targeting_fairness --concurrency 4

# 5. 呼叫官方 mega_study_evaluation.py 並計算 SD 比與對照表
$PY -m twin500_sd score --run qwen35-9b-t0-nothink --study targeting_fairness
```

擴展至全部 19 個研究：

```bash
$PY -m twin500_sd fetch --all-studies
$PY -m twin500_sd preflight --all-studies --golden-check
$PY -m twin500_sd run --run qwen35-9b-t0-nothink --all-studies --concurrency 4
$PY -m twin500_sd score --run qwen35-9b-t0-nothink --all-studies
```

## 4. `targeting_fairness`（`fair1`，預期 357 人）實測結果

- **成功數**：`357 / 357`（`strict` JSON 解析 `357`、`repaired` `0`、`parse_error` `0`、`truncated` `0`）
- **Token 用量**：`prompt_tokens` 37,103–37,916（平均 37,468.3，合計 13,376,174）；`completion_tokens` 111–292（平均 138.2，合計 49,351）
- **選 7 比例**：Human `20.17%` (72/357)、GPT-4.1 (T=0.7) `63.31%`、DeepSeek-R1-0528 (T=0) `65.27%`、Qwen3.5-9B (T=0, no-think) `1.96%` (7/357)

| 模型 | 設定 T | 有效配對數 | Human SD (`ddof=0`) | Model SD (`ddof=0`) | `fair1` SD 比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B (`no-think`) | 0.0 | 357 | 2.076248 | 3.498396 | **1.684961** |
| DeepSeek-R1-0528 | 0.0 | 357 | 2.076248 | 0.609821 | 0.293713 |
| GPT-4.1 (圖 18) | 0.0 | 357 | 2.076248 | 0.748680 | 0.360593 |
| GPT-4.1 | 0.7 | 357 | 2.076248 | 0.883033 | 0.425302 |
| Gemini 2.5 Flash | 0.0 | 357 | 2.076248 | 1.512346 | 0.728403 |
| Gemini 3 Pro | 1.0 | 357 | 2.076248 | 1.211024 | 0.583275 |
| GPT-5 | 1.0 | 357 | 2.076248 | 0.684345 | 0.329607 |
| Fine-tuned GPT-4.1 | 0.7 | 357 | 2.076248 | 2.232649 | 1.075329 |
