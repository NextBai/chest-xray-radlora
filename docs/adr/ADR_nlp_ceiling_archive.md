# ADR: NLP 天花板成立 — 封存 0.8462 收工

> 歷史決策快照（2026-07-02）。本檔數值已於 2026-12-01 依
> `cache/results/nlp_ceiling_verify.json` 校正；外部文獻值（Ark+、TorchXRayVision）
> 屬當時記錄、未經本次查證，詳見 `docs/results.md` §10。

**Date:** 2026-07-02
**Status:** Accepted
**Related:** `docs/blueprints/active/blueprint_glori_breakthrough.mmd`、`ADR_glori_ab_result.md`、`docs/results.md` §8

## Context

2026-07-02 以 `scripts/eval/nlp_ceiling_verify.py`（重構前的時間編號為 `16_`）驗證
NLP 標籤天花板假說，結果寫入 `cache/results/nlp_ceiling_verify.json`：

- `corr_train_noisy_vs_test_auc = -0.697`：標籤噪音系統性壓制 AUROC
- `mean_strong_support_pct = 0.0`（label=0 且 prob>0.9 的比例）：模型從不自信反對 NLP 標籤 → 模型是 NLP 標籤的函數
- `model_view_corrected_mean_auc = 0.9445`：翻轉 `n_flipped_suspects = 6,509` 個嫌疑誤標後，AUROC 自 0.8462 → 0.9445（此為「假設那些標籤是錯的」下的上限估算，非臨床準確度）

當前最佳 = `r16_all_aug_g37` = **0.8462**（單模型第一梯隊；文獻對照 Ark+ 0.8443、TorchXRayVision 0.8580 leaderboard #1 屬未經本次查證的引用）。

## Options

| 選項 | 信心度 | 預期突破 | 風險 |
|---|---|---|---|
| A+C 混合 | 中 | A 邊際 + C 評估 | 兩路分散精力 |
| 純 A (aug/LoRA) | 100% 不退步 | +0.001~0.003 | NLP 天花板下無法超越 0.8580 |
| 純 C (expert 標籤) | 低 | 跳出 NLP 框架 | expert 標籤可得性未知 |
| **封存 0.8462** | **100%** | **0** | **不突破** |

## Decision

**封存 0.8462 收工。**

NLP 天花板成立下:
1. AUROC 軍備競賽在 NLP 標籤框架內無意義(標籤是上限,非模型不夠強)
2. A 案 aug/LoRA 數學上無法超越 0.8580(+0.001~0.003 達不到)
3. 更強 backbone(CheXFound)同樣無效(表徵改善被標籤噪音壓死)
4. 0.8462 已單模型第一梯隊,繼續 GPU 投入邊際不值得

## Tradeoffs

- 放棄 AUROC 突破(0.8462 不再提升)
- 保留 0.8462 第一梯隊成果(超 Ark+,可重現,產物完整)
- 節省 GPU 投入（單人研究，需保留顯存給主線實驗）

## Consequences

- **若未來要超越 SOTA**,須走 C 案:跳出 NLP 標籤框架(expert 標籤子集 / 弱類 SOTA / 其他指標)
- corrected 0.9445 是「標籤若被修正」的估算上限，說明瓶頸在標籤而非模型容量 → C 案有實質潛力
- NIH14 本身無 expert 標籤,C 案需查證 CheXpert uncertainty / PadChest BBox 等外部 expert 信號可得性
- GLoRIProbe 保留在 `src/models/head.py`(未來 ViT-L 復活用,本輪 A/B 已證 Rad-DINO ViT-B 規模不足)
