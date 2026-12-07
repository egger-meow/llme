# Qwen3.5-9B Full Persona 與 Figure 17 的中期比較
[更新版：全量推論暫停時的 50.6% 快照](../2026-12-07-paused/README.md)

**2026-12-07 15:27 台灣時間**。19 個研究已有 6,492 / 13,816 筆受試者 × 研究問卷（46.99%）。每位受試者可參加多個研究。快照固定時，只有廣告投放公平性收滿全部樣本。模型按受試者排程以重用 persona 的前綴快取，因此各研究涵蓋率不同。其餘推論可用既有資料庫續跑。這批先完成的受試者未經隨機抽樣，以下數值是中期描述統計。

## 同一批受試者的跨模型比較

每個 outcome 取 Qwen 與所有列出模型都能跟真人配對的受試者交集，再重新計算每個模型。所有模型的真人數值在共同配對上均一致（容許差 0.000001）。SD Ratio 越接近 1，代表模型回答的分散程度越接近真人。個人作答準確度與相關越高越好，平均數偏移 |Glass’s Δ| 越低越好。SD Ratio、相關與 |Δ| 可用 157 個 outcomes，準確度可用 154 個。[配對核對表](human_alignment.csv)

| model | accuracy | pearson_r | glass_delta_abs | sd_ratio | n_sd |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-9B | 0.681 | 0.127 | 0.648 | 0.771 | 157 |
| GPT-4.1 | 0.752 | 0.201 | 0.325 | 0.634 | 157 |
| Random benchmark | 0.629 | -0.004 | 0.614 | 1.137 | 157 |
| GPT-4.1 (Fig. 18) | 0.757 | 0.241 | 0.320 | 0.612 | 157 |
| DeepSeek-R1-0528 | 0.744 | 0.196 | 0.342 | 0.728 | 157 |
| Gemini 2.5 Flash | 0.742 | 0.207 | 0.412 | 0.686 | 157 |
| Gemini 3 Pro | 0.737 | 0.189 | 0.363 | 0.814 | 157 |
| GPT-5 | 0.740 | 0.202 | 0.437 | 0.625 | 157 |
| Fine-tuned GPT-4.1 | 0.705 | 0.149 | 0.345 | 1.057 | 157 |

Qwen 的平均 SD Ratio 是 **0.771**，比 GPT-4.1 T=0 的 0.612 更接近真人分散程度；但對同一個人，Qwen 的相關只有 **0.127**，低於 GPT-4.1 T=0 的 0.241，準確度也低於所有六個 Figure 17 模型。Qwen 的平均數偏移為 0.648 個真人標準差。分布寬度、平均位置與個人預測表現是三個不同面向。此表沒有做顯著性檢定或複製論文的星號。

![左圖比較同一批人上的各模型平均 SD Ratio，右圖呈現 Qwen 全部可用 outcomes 的分布](sd_comparison.png)

## 原論文全樣本基準

下表用作者釋出的個人層級資料重算。GPT-4.1 和其微調版的 T=0.7，DeepSeek 與 Gemini 2.5 Flash 的 T=0，GPT-5 與 Gemini 3 Pro 的 T=1。另列 Figure 18 的 GPT-4.1 T=0，以及按作者設定重建的均勻亂數基準。Qwen 固定 T=0、Full Persona、no-thinking。各模型的溫度沿用原設定，跨模型差距包含這項差異。[原論文 v5，附錄 G.2](https://arxiv.org/html/2509.19088v5)

| model | accuracy | pearson_r | glass_delta_abs | sd_ratio | n_sd |
| --- | --- | --- | --- | --- | --- |
| GPT-4.1 | 0.748 | 0.197 | 0.354 | 0.634 | 163 |
| Random benchmark | 0.629 | 0.001 | 0.614 | 1.139 | 163 |
| GPT-4.1 (Fig. 18) | 0.752 | 0.232 | 0.348 | 0.615 | 163 |
| DeepSeek-R1-0528 | 0.744 | 0.200 | 0.365 | 0.733 | 163 |
| Gemini 2.5 Flash | 0.740 | 0.206 | 0.443 | 0.685 | 163 |
| Gemini 3 Pro | 0.740 | 0.194 | 0.362 | 0.827 | 162 |
| GPT-5 | 0.738 | 0.193 | 0.468 | 0.633 | 163 |
| Fine-tuned GPT-4.1 | 0.704 | 0.144 | 0.361 | 1.060 | 163 |

原圖六個模型的 SD Ratio 均在小數第三位吻合。GPT-5 的 |Δ| 從已發布個人資料重算為 0.467664，原圖標為 0.467；保留兩個數值及其來源。[原圖讀值 CSV](paper_figure17.csv) · [作者 Figure 17](https://arxiv.org/html/2509.19088v5/figures/accuracy_table_base_models.png)

## 現有 Qwen 資料與分布

使用 Qwen 自己全部可用的配對，平均 SD Ratio **0.760**，中位數 **0.733**，四分位數 **0.566–0.965**。161 個 outcomes 中有 **123 個壓縮（76.4%）**、**38 個放大（23.6%）**。28 個低於 0.5，16 個高於 1.2。配對相關為 0.127，準確度 0.683，|Δ| 0.665。[分布及門檻計數](distribution.csv)

- 最強放大出現在 quantitative_intuition 的個人直覺量表 `I_indiv_mean`（2.143，505 對），其次為 `fair1`（1.685，357 對）及 Netflix 使用量（1.579，164 對）。
- 較多樣本下仍強烈壓縮的例子包括 obedient_twins 的 `task 1 - attitude_change`（0.134，422 對），以及 junk_fees 的 `percent_correct`（0.134，273 對）。兩個 TikTok 策略指標的比值為零，各僅 4 對；該研究依平台使用與注意力題篩選，這兩筆值對單一受試者很敏感。[最高與最低各十個](extremes.csv)
- 各 outcome 在全體平均中等權。例如 hiring_algorithms 有 40 個 outcomes，targeting_fairness 只有 1 個。研究層級結果如下。[研究摘要](qwen_studies.csv)

| study | completed | expected | n_sd | sd_ratio | pearson_r |
| --- | --- | --- | --- | --- | --- |
| accuracy_nudges | 459 | 1003 | 16 | 1.220 | 0.083 |
| affective_priming | 356 | 1000 | 4 | 0.709 | 0.250 |
| consumer_minimalism | 104 | 200 | 4 | 0.845 | 0.003 |
| context_effects | 306 | 501 | 3 | 0.244 | 0.023 |
| default_eric | 344 | 600 | 2 | 0.742 | -0.028 |
| digital_certification | 306 | 600 | 2 | 0.352 | 0.044 |
| hiring_algorithms | 441 | 999 | 40 | 0.796 | 0.071 |
| idea_evaluation | 456 | 1174 | 20 | 0.595 | 0.168 |
| idea_generation | 90 | 200 | 2 | 0.703 | 0.162 |
| infotainment | 212 | 300 | 18 | 0.372 | 0.135 |
| junk_fees | 273 | 400 | 3 | 0.501 | 0.152 |
| obedient_twins | 422 | 1001 | 7 | 0.622 | 0.206 |
| preference_redistribution | 497 | 1198 | 6 | 0.999 | 0.353 |
| privacy | 514 | 1200 | 1 | 1.152 | 0.419 |
| promiscuous_donors | 397 | 799 | 10 | 0.757 | 0.043 |
| quantitative_intuition | 551 | 1435 | 5 | 1.214 | 0.181 |
| recommendation_algorithms | 272 | 598 | 9 | 0.710 | 0.058 |
| story_beliefs | 135 | 251 | 8 | 0.884 | 0.306 |
| targeting_fairness | 357 | 357 | 1 | 1.685 | 0.270 |

## 為什麼有 164、163、161、157

1. 作者的 DV 目錄列出 164 個 outcomes。官方聚合程式排除需真人評創意的 `creativity_rating_byhuman`，一般 baseline 因此有 163 個有效 SD Ratio。Gemini 3 Pro 有 162 個。
2. 這份 Qwen 快照有 161 個有效 SD Ratio。`scenario_open_QI` 需要作者的外部 GPT-4o-mini 分類器，本次沒有分類結果；`algo_knowledge_TikTok` 有 4 對，但這 4 人的真人 SD 為 0，無法作分母。162 個可算相關的 outcomes 中，常數向量依作者慣例記 r=0。
3. 五個 TikTok outcomes 在所有模型上的共同交集各只有 1 人。這五個及 `scenario_open_QI` 均無法估共同樣本 SD，得到 157 個。各 outcome 各自取交集。為避免曝露單人回答，單一配對只列樣本數。[164 列逐項覆蓋及排除原因](qwen_outcomes.csv)

## 廣告投放公平性的原始回答核對

真人與模型閱讀同一段零食廣告情境，接著以 1（非常不公平）到 9（非常公平）評價行銷計畫。逐筆確認 357 份模型輸入含有對應情境，原始 JSON 的 Q2 選項位置、選項文字與評分檔一致。資料中的 embedded target 標記和文字描述方向相反，下表依受試者實際讀到的文字命名。[按情境的完整分數分布](fairness_scores.csv)

| 廣告實際投放對象 | 原始 target 標記 | 人數 | 真人平均 | Qwen 平均 |
| --- | --- | ---: | ---: | ---: |
| 一般大眾 | female | 178 | 7.472 | 7.416 |
| 直接向女性投放 | broad | 179 | 6.380 | 1.022 |

一般大眾情境中，Qwen 有 106 / 178 次給 9 分。直接向女性投放時，175 / 179 次給 1 分。真人對兩情境的平均評分相差 1.092 分，Qwen 相差 6.393 分。這個跨情境落差解釋了合併兩組後 Qwen SD 達 3.498、真人 SD 為 2.076 的現象。這是對原始輸出的描述；不代表同一情境內每個人的預測都更分散。[核對結果](fairness_conditions.csv)

## 評分與重現

- **配對與尺度**。正常化 PID，沿用各研究官方 evaluator 的題項計分與納入規則。每個 outcome 配對有限值，使用母體標準差（ddof=0）。MAE 以題目原單位呈現，準確度為 1 − MAE / 指定量尺範圍。依官方規則 `log_WTP`、`DAT_perf`、`SSPT` 不計準確度。|Glass’s Δ| 為平均差絕對值除以真人 SD。跨 outcome 對準確度、SD Ratio、|Δ| 各自取算術平均；Pearson r 先做 Fisher z 轉換，以配對人數加權平均再轉回。[官方聚合程式](https://github.com/TianyiPeng/Twin-2K-500-Mega-Study/blob/afe2bb933fce377ed196f441a4c12962cb55a53a/post_metric_calculation/compute_vector_metrics.py)
- **全部結果**。`available` 使用每個模型自身可用的配對（Qwen 為中期，官方模型為全樣本）；`common_pairs` 才是可直接在相同人員與 outcomes 上比較的結果。逐 outcome CSV 包含雙方平均數與 SD、配對數、SD Ratio、r、MAE、準確度與 |Δ|。[完整模型 × outcome 表](model_outcomes.csv) · [模型摘要](model_summary.csv)
- **實驗檢查**。13,816 份 prompt 均能對上完整 persona，問卷題數核對及 6,492 個已作答 prompt 的雜湊核對皆零差異。所有研究先前保存的真人 round-trip 評分檔中，有限配對逐值一致。全量 prompt 為 37,103–49,949 tokens。context 65,536；既有推論程式對 190 份 junk_fees prompt 縮小輸出預算，最低 15,523，其他 prompt 可用 16,384。6,492 筆回答皆為 strict JSON，推論記錄的 reasoning tokens 合計為 0。[逐研究 preflight](preflight.csv) · [人數及 token 用量](coverage.csv)
- **轉碼**。中期計分只送出已完成且對齊的問卷。單列矩陣題可接受純量答案，矩陣的有效位置轉回問卷定義的標籤，避免模型自由改寫量尺文字影響 evaluator。junk_fees 依官方方式對每一類只計第一個實際答案欄位。上述處理均由已保存的回答重算。嚴格 JSON 成功仍可能在官方題項篩選後減少配對。
- **快照與重跑**。原始回答、persona、逐人資料與 SQLite 備份保存在本地忽略目錄 `ref/twin500_sd/`。Git 保存加總數據、圖、程式與各資料庫雜湊。相同快照可重建此表；使用持續累積的 live run 會得到新樣本。[快照時間、版本、參數與指紋](metadata.json) · [模型與資料下載說明](../../../twin500_sd/README.md)

從 repository root，在 twin500 環境執行。下列指令讀取已保存的本地快照。

```sh
SNAP=interim-20261207-1527
OUT=docs/twin500/2026-12-07-interim
OPENAI_API_KEY='' python -m twin500_sd score --run "$SNAP" --all-studies --completed-only
python -m twin500_sd.interim --run "$SNAP" --out "$OUT"
python -m twin500_sd.snapshot_audit --run "$SNAP" --out "$OUT"
```
