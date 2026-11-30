# ADR: NLP 天花板成立 — 封存 0.8462 收工

**Date:** 2026-07-02
**Status:** Accepted
**Related:** blueprint_glori_breakthrough.mmd, ADR_glori_ab_result.md, memory:nih-nlp-ceiling-verified

## Context

2026-07-02 以 `scripts/16_nlp_ceiling_verify.py` 驗證 NLP 標籤天花板假說:

- `corr(train_noisy_pos_rate, test_AUROC) = -0.699`:標籤噪音系統性壓制 AUROC
- `strong_support%(label=0, prob>0.9) = 0.000`:模型從不自信反對 NLP 標籤 → 模型是 NLP 標籤的函數
- `model_view corrected AUROC = 0.9443`:翻轉 6544 個嫌疑誤標後 AUROC 0.8458→0.9443,模型潛力被 NLP 標籤壓制 ~0.1

當前 SOTA = `r16_all_aug_g37` = **0.8462**(單模型第一梯隊,超 Ark+ 0.8443,距 TorchXRayVision 0.8580 leaderboard #1 僅 0.0118)。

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
- 節省 GPU 投入(隔壁棚訓練優先)

## Consequences

- **若未來要超越 SOTA**,須走 C 案:跳出 NLP 標籤框架(expert 標籤子集 / 弱類 SOTA / 其他指標)
- corrected 0.9443 證模型潛力 0.94 在,瓶頸純標籤 → C 案有實質潛力
- NIH14 本身無 expert 標籤,C 案需查證 CheXpert uncertainty / PadChest BBox 等外部 expert 信號可得性
- GLoRIProbe 保留在 `src/models/head.py`(未來 ViT-L 復活用,本輪 A/B 已證 Rad-DINO ViT-B 規模不足)
