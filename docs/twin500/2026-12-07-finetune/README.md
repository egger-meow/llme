# Qwen3.5-9B 小規模 Fine-tuning 實驗與 Mini Figure 17 評估報告

本實驗於 `llme` 分支 `exp/twin500-sd` 重現 *Digital Twins are Funhouse Mirrors*（Appendix G.2 與 `fine_tuning/launch_finetuning_job.py`）的「Masked 歷史問卷 → Completed 歷史問卷」監督式微調（SFT）方法，以 `64` 位與所有 19 個 Mega-Study 完全無重疊的受試者訓練 `Qwen3.5-9B` LoRA adapter（`qwen3.5-9b-twin500-ft64`），並在 4 個代表性研究各 `100` 位分層抽樣受試者（共 `48` 個 outcomes）上，對齊相同配對受試者比較 **Qwen Original**、**Qwen Fine-tuned**、**GPT-4.1**（`T=0` / `T=0.7`）、**Fine-tuned GPT-4.1**（`T=0` / `T=0.7`）及其他 4 個公開 baseline 與 Random benchmark。

---

## 1. 核心結論（Mini Figure 17 與 Paired 差異檢定）

在固定 **Full Persona、`T = 0.0`、`no-thinking`、完全相同推論 prompt** 下，微調前後皆達到 **100% 輸出格式成功率（400/400 `strict` JSON）**，但 Qwen3.5-9B 的變異行為出現與 GPT-4.1 **相反**的變化方向（以下為 `48` 個 outcomes、配對 `B = 2,000` 次分層受試者 bootstrap 的實際結果）：

| 模型 | Outcomes | 輸出成功率 | 總 SD Ratio (95% CI) | 組內 Within SD Ratio (95% CI) | Fisher-z `r` (95% CI) | 準確度 `1 - MAE/Range` | 平均 \|Glass Δ\| |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-9B (Orig, T=0)** | 48 | 100.0% | **0.8546** [0.6882, 1.0233] | **0.8227** [0.6550, 0.9937] | **0.1310** [0.0618, 0.1963] | 0.7294 | 0.5154 |
| **Qwen3.5-9B (FT-64, T=0)** | 48 | 100.0% | **0.4603** [0.4106, 0.5163] | **0.4647** [0.4152, 0.5205] | **0.0316** [-0.0406, 0.1116] | **0.7326** | 0.7195 |
| GPT-4.1 (T=0.7) | 48 | — | 0.7422 [0.7014, 0.7947] | 0.7372 [0.6960, 0.7894] | 0.2235 [0.1743, 0.2736] | 0.7768 | 0.3885 |
| GPT-4.1 (Fig. 18, T=0) | 48 | — | 0.6776 [0.6432, 0.7213] | 0.6709 [0.6366, 0.7148] | 0.2143 [0.1688, 0.2596] | 0.7793 | 0.4099 |
| DeepSeek-R1-0528 (T=0) | 48 | — | 0.7848 [0.7364, 0.8480] | 0.7776 [0.7285, 0.8399] | 0.1493 [0.0910, 0.2137] | 0.7645 | 0.4369 |
| Gemini 2.5 Flash (T=0) | 48 | — | 0.7643 [0.6656, 0.8729] | 0.7604 [0.6619, 0.8652] | **0.2302** [0.1725, 0.2914] | **0.7813** | **0.3602** |
| Gemini 3 Pro (T=1) | 48 | — | 0.9424 [0.8980, 0.9979] | 0.8779 [0.8389, 0.9273] | 0.1974 [0.1599, 0.2402] | 0.7577 | 0.4186 |
| GPT-5 (T=1) | 48 | — | 0.7242 [0.6893, 0.7676] | 0.6570 [0.6277, 0.6913] | 0.2296 [0.1896, 0.2741] | 0.7774 | 0.4278 |
| **Fine-tuned GPT-4.1 (T=0.7)** | 48 | — | **1.3154** [1.2325, 1.4239] | **1.3250** [1.2426, 1.4335] | 0.1531 [0.0908, 0.2126] | 0.6905 | 0.6438 |
| **Fine-tuned GPT-4.1 (T=0)** | 48 | — | **1.1517** [1.0350, 1.2870] | **1.1608** [1.0438, 1.2998] | 0.1985 [0.1312, 0.2688] | 0.6265 | 1.3422 |
| Random benchmark | 48 | — | 1.2224 [1.1595, 1.3050] | 1.2331 [1.1734, 1.3145] | 0.0123 [-0.0152, 0.0392] | 0.6600 | 0.6033 |

### Paired Fine-tuning 效應（同一組受試者重抽樣 95% CI）

- **Qwen3.5-9B (`FT-64 - Orig`, 均為 `T=0`)**：
  - 總 SD Ratio：`Δ = -0.3966`（95% CI `[-0.5533, -0.2458]`）；48 個 outcomes 中有 **47/48 下降**、僅 `preference_redistribution / Father education` 微幅上升（`0.5504 → 0.5709`）。
  - 組內 Within-SD Ratio：`Δ = -0.3596`（95% CI `[-0.5181, -0.2073]`）。
  - Fisher-z 相關係數 `r`：`Δ = -0.0971`（95% CI `[-0.1676, -0.0229]`）。
  - 準確度：`Δ = +0.0035`（95% CI `[-0.0077, +0.0143]`，主要因原本在 `targeting_fairness` 的極端偏態被拉回眾數）。
- **對照 GPT-4.1 同溫微調（`Fine-tuned GPT-4.1 T=0 - GPT-4.1 T=0`）**：
  - 總 SD Ratio：`Δ = +0.4763`（95% CI `[+0.3668, +0.5948]`）；組內 Within-SD Ratio：`Δ = +0.4924`（95% CI `[+0.3804, +0.6125]`）。
  - 準確度顯著下降 `Δ = -0.1527`（95% CI `[-0.1745, -0.1299]`），平均 `|Glass Δ|` 升至 `1.3422`。

![Mini Figure 17 模型比較](mini_figure17.png)

---

## 2. 治療組內 vs 組間變異數分解（Law of Total Variance）

使用總變異數恆等式 $\mathrm{Var}(Y) = \mathbb{E}[\mathrm{Var}(Y \mid G)] + \mathrm{Var}(\mathbb{E}[Y \mid G])$（`ddof=0`）對多組實驗（`targeting_fairness` 依 `Segment`、`privacy` 依 `Group`、`hiring_algorithms` 的 `job1..4_item1..8` 依 `cond_job1..4`）拆解後，揭示一個關鍵結構性現象：

| 研究 | 模型 | 總 SD Ratio | 組內 Within SD Ratio | 組間 Between SD Ratio | 真人組間變異占比 | 模型組間變異占比 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `targeting_fairness` (`fair1`) | Qwen3.5-9B (Orig, T=0) | **1.8956** | **0.8839** | **4.8125** | 12.56% | **80.99%** |
| `targeting_fairness` (`fair1`) | Qwen3.5-9B (FT-64, T=0) | 0.4700 | 0.5004 | 0.1250 | 12.56% | **0.89%** |
| `targeting_fairness` (`fair1`) | GPT-4.1 (Fig. 18, T=0) | 0.4546 | 0.4177 | 0.6563 | 12.56% | 26.19% |
| `targeting_fairness` (`fair1`) | Fine-tuned GPT-4.1 (T=0) | 1.0432 | 1.1041 | 0.4219 | 12.56% | 2.05% |
| `privacy` (`PPV`) | Qwen3.5-9B (Orig, T=0) | **1.1450** | 0.6681 | **1.6608** | 37.40% | **78.69%** |
| `privacy` (`PPV`) | Qwen3.5-9B (FT-64, T=0) | 0.5775 | 0.6061 | 0.5264 | 37.40% | 31.07% |
| `privacy` (`PPV`) | GPT-4.1 (Fig. 18, T=0) | 0.6878 | **0.2904** | 1.0601 | 37.40% | **88.84%** |
| `privacy` (`PPV`) | Fine-tuned GPT-4.1 (T=0) | 0.8325 | 0.7878 | 0.9023 | 37.40% | 43.94% |
| `hiring_algorithms` (32 multi-arm) | Qwen3.5-9B (Orig, T=0) | 0.7601 | 0.7588 | 1.0079 | 2.16% | 2.19% |
| `hiring_algorithms` (32 multi-arm) | Qwen3.5-9B (FT-64, T=0) | 0.4260 | 0.4308 | 0.1086 | 2.16% | 0.03% |

1. **原版 Qwen3.5-9B 在 `targeting_fairness` 的 1.896 高標差主要來自情境極化，而非個體差異**：
   - 真人（`n=100`）：`Segment=1`（廣投）平均 `7.64`（SD `1.520`）、`Segment=2`（只投女性）平均 `6.36`（SD `1.841`），組間僅佔總變異 `12.56%`。
   - 原版 Qwen3.5-9B：`Segment=1` 平均 `7.16`（SD `2.111`），`Segment=2` 則 **`50/50` 全數回答 `1`**（平均 `1.00`, SD `0.000`），使總變異有 **80.99% 來自組間差異**。
2. **Fine-tuned Qwen3.5-9B (`FT-64`) 出現明顯眾數收斂（Mode Collapse）**：
   - 經 SFT 後，`targeting_fairness` 兩組皆收斂至選項 `7`（`Segment=1`: `7.32`, SD `0.733`；`Segment=2`: `7.48`, SD `0.943`），`qwen_pct_7` 從 `2%` 跳至 `78%`（貼近 GPT-4.1 的 `70%`），組間變異占比驟降至 `0.89%`。
   - `preference_redistribution / Work vs Luck` 甚至從 `1.2137` 完全塌縮至 `0.0000`（`96/96` 全選 `1`）；`Redistribution 1` 有 `95%` 集中於選項 `4`；`privacy / PPV` 有 `62%` 集中於 `5`、`26%` 集中於 `7`。
3. **方法診斷與可能原因（與論文 Appendix G.2 對照）**：
   - 原論文訓練全體數千名訓練樣本（`gpt-4.1-2025-04-14`），且完整助理輸出高達 ~34.5k tokens，其中約 **95% tokens 為題目與選項複誦**，實際僅 ~5% 為 `Answer:` tokens。
   - 在 `64` 位訓練樣本 × `3 epochs`（48 steps）、`T=0` greedy 推論下，9B 小模型透過 LoRA 很快學會整份問卷格式與平均分佈先驗，但因有效 `Answer:` 監督信號有限且樣本數遠小於作者全量訓練集，反而強化了對「安全高頻眾數」的收斂，並壓抑了對情境差異與個人題項的敏感度。

![各研究回答分布比較](response_distributions.png)

![微調前後 48 個 Outcomes 散佈比較](before_after_scatter.png)

---

## 3. 與原文 Appendix G.2 的實作對照及上游 Bug 修復

| 項目 | 原論文 Appendix G.2 / 上游程式 | 本次小規模實作 (`qwen3.5-9b-twin500-ft64`) |
| --- | --- | --- |
| 模型 | `gpt-4.1-2025-04-14`（OpenAI API） | 本地 `Qwen/Qwen3.5-9B`（revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`），`bf16` LoRA (`r=16, alpha=16, 29.1M trainable = 0.308%`) |
| 訓練環境 | OpenAI Fine-tuning API | 獨立環境 `/home/cthou/NAS2/cthou/llm/envs/finetune`（`torch 2.14.0+cu132`, `unsloth 2026.12.3`, `trl 1.15.0`, `peft 0.22.0`），不改動既有 `vllm` 環境 |
| 訓練資料與防洩漏 | Twin-2K-500 歷史問卷（Masked → Completed），不用評估研究答案 | 從 **270 位完全未參加任何 19 個 Mega-Study** 的受試者中隨機抽 `64` 訓練 + `8` 驗證（`seed=42`），確保零重疊、零標籤洩漏 |
| 空白壓縮處理 | `launch_finetuning_job.py` 先執行 `re.sub(r"\s{2,}", " ", text)` 再執行 `mask_answers()`，**意外將 `\n\n` 壓成空白，導致第 2 題起約 630 題題幹黏在上一題 `Answer:` 行尾而被整行刪除** | 改以 **無損保留換行壓縮（`lossless_compact_persona`）**：只摺疊縮排選項與多餘空行，保留每題開頭與每行 `Answer:` 邊界，全部 `~631` 題題幹與答案 100% 保留 |
| 序列長度與 Loss Mask | 上限 `65,536` tokens | 完整序列 `67,087–68,365` tokens（`max_seq_len=70000`、**0 截斷**），`completion_only=True`（僅計算 assistant 實際內容與 `<|im_end|>` loss），`enable_thinking=False` |
| 超參數與收斂 | `3 epochs`, `batch_size=4`, OpenAI `lr_multiplier=2` | `3 epochs`（48 steps）, `per_device_bs=1 × grad_accum=4`（有效 `bs=4`）, cosine `lr=2e-4`, `warmup_ratio=0.1`；訓練耗時 `64.47 分鐘`、VRAM 峰值 `26.11 GB`；`eval_loss` 單調下降：`0.027475` → `0.026776` → `0.026685`（`train_loss = 0.025681`） |
| 推論對照設定 | `temperature=0` 與 `temperature=0.7`（後者改寫提示詞並強制 JSON） | `Qwen Orig` 與 `Qwen FT-64` 皆嚴格固定 **Full Persona、`T=0`、`no-thinking`、相同原始 prompt**；兩者皆達 `400/400 strict` JSON |

---

## 4. 四個評估研究的逐研究摘要（各 100 位分層抽樣受試者）

| 研究 | Outcomes | 配對 `n` | Qwen Orig SD Ratio | Qwen FT-64 SD Ratio | Qwen Orig `r` | Qwen FT-64 `r` | GPT-4.1 (T=0) SD Ratio | FT GPT-4.1 (T=0) SD Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `targeting_fairness` | 1 | 100.0 | 1.8956 | 0.4700 | 0.3690 | 0.1828 | 0.4546 | 1.0432 |
| `privacy` | 1 | 100.0 | 1.1450 | 0.5775 | 0.3961 | 0.0212 | 0.6878 | 0.8325 |
| `preference_redistribution` | 6 | 96.5 | 1.0069 | 0.4112 | 0.3116 | 0.1472 | 0.9580 | 1.0756 |
| `hiring_algorithms` | 40 | 100.0 | 0.7985 | 0.4645 | 0.0848 | 0.0065 | 0.6408 | 1.1738 |

---

## 5. Deliverables 檔案索引

- [資料切分與抽樣 manifest（不含原始文字）](split_manifest.json)
- [Smoke Test 遙測紀錄](smoke_test_log.json)
- [Mini Figure 17 模型總表 CSV](model_summary.csv)
- [逐 48 Outcomes 微調前後比較 CSV](before_after_outcomes.csv)
- [Paired Bootstrap 95% 信賴區間 CSV（B=2000）](paired_bootstrap_cis.csv)
- [治療組內 vs 組間變異數分解 CSV](variance_decomposition.csv)
- [極端變化與異常案例 CSV](extremes_and_anomalies.csv)
- [完整訓練與評估 Metadata JSON](training_and_eval_metadata.json)
- 圖表：[mini_figure17.png](mini_figure17.png) · [response_distributions.png](response_distributions.png) · [before_after_scatter.png](before_after_scatter.png)

> 註：既有的 19 研究全量原版推論快取（[ref/twin500_sd/runs/qwen35-9b-t0-nothink/](../../../ref/twin500_sd/runs/qwen35-9b-t0-nothink/)）已於 `eval_sub100/` 隔離評估並完整保留，後續隨時可用 `--all-studies` 續跑其餘未完成研究。

---

## 6. 完整重現指令（單卡 `--gpu 0`）

於 `/home/cthou/NAS2/cthou/llme` 下執行：

```bash
# 1. 產生零洩漏 64/8 訓練與 4x100 分層評估切分
/home/cthou/NAS2/cthou/llm/envs/twin500/bin/python -m twin500_sd prepare-finetune

# 2. (可選) 2-step VRAM / 吞吐 smoke test
/home/cthou/NAS2/cthou/llm/bin/llm-ctl finetune qwen3.5-9b \
  --train-file ref/twin500_sd/finetune/train_64_full_compact.jsonl \
  --val-file ref/twin500_sd/finetune/val_8_full_compact.jsonl \
  --as qwen3.5-9b-twin500-ft64 --gpu 0 --precision bf16 \
  --lora-r 16 --lora-alpha 16 --epochs 3 --batch-size 1 --grad-accum 4 --lr 2e-4 \
  --max-seq-len 70000 --smoke-test \
  --smoke-log docs/twin500/2026-12-07-finetune/smoke_test_log.json

# 3. 正式 3-epoch LoRA SFT 微調（自動登錄至 models.yaml 與 BOOK.md）
/home/cthou/NAS2/cthou/llm/bin/llm-ctl finetune qwen3.5-9b \
  --train-file ref/twin500_sd/finetune/train_64_full_compact.jsonl \
  --val-file ref/twin500_sd/finetune/val_8_full_compact.jsonl \
  --as qwen3.5-9b-twin500-ft64 --gpu 0 --precision bf16 \
  --lora-r 16 --lora-alpha 16 --epochs 3 --batch-size 1 --grad-accum 4 --lr 2e-4 \
  --max-seq-len 70000

# 4. 單卡啟動掛載 LoRA 的 vLLM server（結束務必 llm-ctl stop --all）
/home/cthou/NAS2/cthou/llm/bin/llm-ctl serve qwen3.5-9b \
  --with-lora qwen3.5-9b-twin500-ft64 --gpu 0 --port 8768 \
  --max-model-len 65536 --gpu-mem 0.78 --max-num-seqs 4

# 5. 補齊原版 Qwen 尚缺樣本並跑完 400 筆 Fine-tuned Qwen 推論
OPENAI_API_KEY='' /home/cthou/NAS2/cthou/llm/envs/twin500/bin/python -m twin500_sd run \
  --run qwen35-9b-t0-nothink --endpoint http://127.0.0.1:8768/v1 --model qwen3.5-9b \
  --pids-file docs/twin500/2026-12-07-finetune/split_manifest.json --concurrency 3

OPENAI_API_KEY='' /home/cthou/NAS2/cthou/llm/envs/twin500/bin/python -m twin500_sd run \
  --run qwen35-9b-ft64-t0-nothink --endpoint http://127.0.0.1:8768/v1 --model qwen3.5-9b-twin500-ft64 \
  --pids-file docs/twin500/2026-12-07-finetune/split_manifest.json --concurrency 3

# 6. 停止 vLLM 並產出計分與 Mini Figure 17 報表
/home/cthou/NAS2/cthou/llm/bin/llm-ctl stop --all
OPENAI_API_KEY='' /home/cthou/NAS2/cthou/llm/envs/twin500/bin/python -m twin500_sd score \
  --run qwen35-9b-t0-nothink --pids-file docs/twin500/2026-12-07-finetune/split_manifest.json
OPENAI_API_KEY='' /home/cthou/NAS2/cthou/llm/envs/twin500/bin/python -m twin500_sd score \
  --run qwen35-9b-ft64-t0-nothink --pids-file docs/twin500/2026-12-07-finetune/split_manifest.json
/home/cthou/NAS2/cthou/llm/envs/twin500/bin/python -m twin500_sd finetune-report \
  --orig-run qwen35-9b-t0-nothink --ft-run qwen35-9b-ft64-t0-nothink \
  --manifest docs/twin500/2026-12-07-finetune/split_manifest.json \
  --out-dir docs/twin500/2026-12-07-finetune
```
