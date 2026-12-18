# 實驗設計：Target-Person Profile Answer-Only Fine-Tuning（測試受試者歷史 Profile 微調）

> **前置實證依據**：見 [2026-12-18-eda/README.md](../2026-12-18-eda/README.md)。
> **資料安全邊界**：所有訓練僅使用 **Twin-2K-500 歷史問卷（Wave 1–4 `full_persona`）**，**嚴禁**包含任何 19 個 Mega-Study 的評估題目或人類答案（Zero Mega-Study Outcome Leakage）。

---

## 1. 研究問題與核心混淆變項（Core Confound）

過去的 `FT-64-answer-only`（`qwen3.5-9b-twin500-ft64-answer-only`）是在 **64 位與 19 個 Mega-Study 完全無重疊的受試者**（`train_64_disjoint`）上微調。這次我們希望回答兩個核心問題：

1. **個人化記憶效應**：如果直接對 **Testing 受試者自己的歷史問卷 Profile** 做 Answer-Only SFT，模型在下游未見過的 Mega-Study 題目上，是否能顯著提升個體對齊度（`within_r`）與準確度，還是只會加劇眾數收斂（Mode Collapse）？
2. **EDA 揭露的雙重干擾**：
   - **人口偏移**：`train_64_disjoint` 與 `eval_358` 在年齡（TVD = `0.266`, $p = 0.0005$）、就業（TVD = `0.179`, $p = 0.020$）與收入（TVD = `0.171`, $p = 0.038$）上存在顯著分布偏移。
   - **樣本數 / 步數混淆**：若直接拿 `FT-64-disjoint`（`N=64`, `48 steps`）比較 `FT-358-target`（`N=358`, `268 steps`），將無法區分「看到目標受試者本人 Profile」與「訓練樣本數增加 5.6 倍 / 步數增加 5.6 倍」的貢獻。

因此，本實驗設計以 **Exact Matched-N=64 控制組** 為最高優先級基準，再擴展至全體 `358` 位測試受試者與高資訊量診斷實驗。

---

## 2. 受控實驗組設計（Controlled Experimental Arms）

統一超參數基準（對齊既有 `qwen3.5-9b-twin500-ft64-answer-only`）：
- **Base Model**：`Qwen/Qwen3.5-9B`（`bf16`, `enable_thinking=False`）
- **LoRA**：`r=16, alpha=16, dropout=0.0`，`target_modules=q,k,v,o,gate,up,down`
- **Training**：`TWIN500_ANSWER_ONLY=1`, `completion_only=True`, `max_seq_len=70000`, `batch_size=1, grad_accum=4`（有效 `bs=4`）, `lr=2e-4` (cosine, `warmup_ratio=0.1`), `epochs=3`
- **Eval**：固定於 `docs/twin500/2026-12-07-finetune/split_manifest.json` 的 4 研究 × 100 人（`400` 推論、`358` 不重複 PID、`48` outcomes），`T=0.0`（及診斷 `T=0.7` × 3 seeds）。

### 既有基準（已完成）
- **Arm 0a — `Base`**：`qwen3.5-9b`
- **Arm 0b — `FT-64-disjoint (answer-only)`**：`64` 位零重疊受試者，`48 steps`

### 新增核心實驗組

| Arm | 訓練集來源 | 樣本數 / 步數 | 核心目的與可解鎖的乾淨比較 |
| --- | --- | --- | --- |
| **Arm 1（最高優先）**<br>`FT-64-target (answer-only)` | 從 `eval_358` 分層抽樣 `64` 位測試受試者（如 4 研究各 16 位依 treatment arm 分層，並標記多研究重疊 PID） | `N = 64`<br>`48 steps`（~56 分鐘） | **1 次低成本訓練即可同時做 3 組乾淨比較**：<br>1. **Between-model（64 位 seen-profile 子集）**：`FT-64-target` vs `FT-64-disjoint` vs `Base`（完全控制 N 與 steps 的純目標身份效應）<br>2. **Within-model**：同一個 adapter 內，`64` 位 seen-profile vs `294` 位 unseen-profile<br>3. **Sanity check（294 位 unseen 子集）**：`FT-64-target` vs `FT-64-disjoint`（檢驗人口偏移修正效應） |
| **Arm 2**<br>`FT-358-target (answer-only)` | 全部 `358` 位不重複測試受試者的歷史 Profile | `N = 358`<br>`268 steps`（~5.2 小時） | 讓 4 個研究達到 **100/100 full seen-profile** 統計檢定力；於 **Epoch 1 (90 steps) / Epoch 2 (179 steps) / Epoch 3 (268 steps)** 存 checkpoint，追蹤記憶增益與分散度塌縮（dispersion collapse）的動態曲線。 |
| **Arm 3（選做對照）**<br>`FT-358-disjoint (answer-only)` | 從非 `eval_358` 池（`1,700` 人）抽 `358` 人（可依 age/employment 匹配或隨機抽樣） | `N = 358`<br>`268 steps` | 將「N=64→358 規模效應」與「Target-Person 個人化效應」完全正交拆解。 |

---

## 3. 高資訊量小實驗與診斷（High-Information Diagnostics）

### 診斷 A：Profile-NLL 個人化記憶檢驗（~2 分鐘 GPU，極高資訊量）
- **做法**：沿用 `docs/twin500/2026-12-10-answer-only/validation_nll.py` 的邏輯，計算 `Base`、`FT-64-disjoint`、`FT-64-target`、`FT-358-target` 在 `eval_358` 歷史 Profile `Answer:` tokens 上的 NLL。
- **檢驗假說**：
  1. `FT-64-target` 在 **64 位 seen PIDs** 上的 `Answer:` NLL 降幅是否顯著大於 **294 位 unseen PIDs**？（確認模型是真的記住特定人的特質，還是只學到群體先驗）。
  2. **跨層關聯**：單一受試者的歷史 Profile NLL 降幅（$\Delta\text{NLL}_i$），是否正相關於該受試者在 Mega-Study 的預測準確度或誤差縮減？

### 診斷 B：Conditioning Format Ablation（解決 EDA 發現的 Masked 模板落差，N=64）
- **動機**：EDA 顯示 `mask_answers()` 後的 user prompt 逐行 Jaccard 相似度高達 `0.806`，訓練時模型幾乎看不到個人歷史線索，與測試時「完整呈現 631 題歷史答案」的格式落差極大。
- **設計**：在相同的 `64` 位受試者（`train_64_target`）上，新增一個低成本變體：
  - **Partial-Mask Conditioning（`Wave 1–3 Completed → Wave 4 Masked`）**：user prompt 保留前 ~75% 歷史題目與真實答案作為個人化 context，僅遮罩最後 ~25%（~158 題）要求 assistant 補全，並維持 `TWIN500_ANSWER_ONLY=1` 只對最後 ~25% 的 `Answer:` 算 loss。
- **預期資訊量**：直接驗證「關閉 Train–Test Conditioning Gap」能否顯著緩解 `hiring_algorithms` 的 `within_sd_ratio` 塌縮（`0.371`）並拉高 `within_r`。

### 診斷 C：Temperature × Multi-Draw（`T=0` vs `T=0.7` × 3 seeds）
- 對 `FT-64-target`（及 `FT-358-target` 最佳 epoch）補跑 `T=0.7` × 3 seeds，檢查目標受試者微調是否改變「高溫拉高單次分散度、但多抽平均降低 `within_r`」的 tradeoff（特別是 `targeting_fairness` 與 `hiring_algorithms`）。

---

## 4. 硬體現況與執行建議（GPU Compliance）

1. **目前本機 GPU 狀態（2026-12-18 04:41）**：
   - 本機僅有 1 張 `NVIDIA GeForce RTX 3090 (24 GB)`，目前由其他使用者（`azyen`）的兩個 `blender` 程序佔用（GPU 利用率 `94%`），**依規則不可啟動任何 GPU 作業**。
2. **VRAM 與跨機執行建議**：
   - 既有 `bf16`、`max_seq_len=70000` 實驗在 `RTX 5090 (32 GB)` 上實測峰值為 **`26.11 GB` allocated / `28.75 GB` reserved**，已超過 `24 GB` 顯卡容量。
   - **建議執行順序**：
     - **首選**：在 `RTX 5090 (32 GB)` 伺服器空閒時，直接用相同 `bf16` + `max_seq_len=70000` 執行 **Arm 1 (`FT-64-target`, ~56 min)** → **診斷 A (NLL, ~2 min)** → 視 Arm 1 結果決定是否接續 **Arm 2 (`FT-358-target`, ~5.2 hr)** 與 **診斷 B (Partial-Mask Ablation, ~56 min)**。
     - **備選（若僅能在 24 GB RTX 3090 執行）**：改用 `--precision 4bit` 或 `wave_chunks` 切塊訓練（需同步補跑一個相同設定的 `FT-64-disjoint` 對照組以維持公平比較）。
