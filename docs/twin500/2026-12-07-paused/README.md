# Qwen3.5-9B 重現暫停時的結果

2026-12-07 16:21 台灣時間暫停原本的全量推論。19 個研究共完成 **6,996 / 13,816 份問卷（50.6%）**，較前版增加 **504 份**。每份問卷對應一個人與一個研究。同一位受試者可能參加多個研究。原本的設定為 T=0、Full Persona、no-thinking。另一個 agent 參照論文第 4.1 節進行的小規模微調是獨立實驗。

每個 outcome 取所有模型和真人都有有效資料的受試者交集，重新計算下表。完成順序決定了此次樣本，因此結果仍屬中期描述統計。[上一版與 Figure 17 方法說明](../2026-12-07-interim/README.md)

| 模型 | SD outcomes | 準確度 | Pearson r | 平均絕對 Glass Δ | SD Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 157 | 0.681 | 0.125 | 0.647 | 0.773 |
| GPT-4.1 | 157 | 0.751 | 0.200 | 0.325 | 0.634 |
| Random benchmark | 157 | 0.630 | -0.002 | 0.610 | 1.137 |
| GPT-4.1 (Fig. 18) | 157 | 0.756 | 0.237 | 0.321 | 0.612 |
| DeepSeek-R1-0528 | 157 | 0.745 | 0.200 | 0.339 | 0.731 |
| Gemini 2.5 Flash | 157 | 0.742 | 0.205 | 0.411 | 0.687 |
| Gemini 3 Pro | 157 | 0.736 | 0.191 | 0.366 | 0.814 |
| GPT-5 | 157 | 0.740 | 0.202 | 0.435 | 0.625 |
| Fine-tuned GPT-4.1 | 157 | 0.704 | 0.149 | 0.345 | 1.057 |

使用 Qwen 自身全部可用配對時，161 個有效 SD outcomes 中有 122 個壓縮（75.8%）、39 個放大（24.2%）。平均 SD Ratio 為 0.761，中位數為 0.732。

![共同樣本比較與 Qwen SD Ratio 分布](sd_comparison.png)

- [各研究完成數與 token 用量](coverage.csv) · [逐研究摘要](qwen_studies.csv)
- [164 個 outcomes 與缺值原因](qwen_outcomes.csv) · [所有模型逐 outcome 指標](model_outcomes.csv) · [模型摘要](model_summary.csv)
- [SD Ratio 分布](distribution.csv) · [極端 outcomes](extremes.csv) · [公平性核對](fairness_conditions.csv)
- [Preflight](preflight.csv) · [真人分數一致性](human_alignment.csv) · [快照與執行資訊](metadata.json)

原始回答與凍結快照保存在本機。從 repository root 以 twin500 環境重算這版：

```sh
SNAP=interim-paused-20261207
OUT=docs/twin500/2026-12-07-paused
OPENAI_API_KEY='' python -m twin500_sd score --run "$SNAP" --all-studies --completed-only
python -m twin500_sd.interim --run "$SNAP" --out "$OUT"
python -m twin500_sd.snapshot_audit --run "$SNAP" --out "$OUT"
```
