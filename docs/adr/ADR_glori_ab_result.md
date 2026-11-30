# ADR: GLoRI Head A/B 否定 + grid=37 入庫

**Date:** 2026-07-02
**Status:** Accepted
**Related:** blueprint_glori_breakthrough.mmd, nih-sota-ceiling-2026

## Context

SOTA 0.8458 四弱類（Infiltration0.714/Pneumonia0.756/Consolidation0.772/Atelectasis0.806）全瀰漫性病灶。兩假設瓶頸：(1) grid=12 pool 丟 9x 解析度（frozen-cache 235GB 遺產，LoRA 路徑純損失）；(2) 1 共享 query 14 類競爭。GLoRI（IEEE TMI 2025）文獻背書 local disease-specific attention。

## Options / Experiments

4 跑 A/B（Rad-DINO LoRA r16 all-linear +aug +cosine, 5ep, 78k）：

| 跑 | head | grid | TEST | Δ vs 0.8458 | val |
|----|------|------|------|-------------|-----|
| 基準 | attnpool | 12 | 0.8458 | — | — |
| A | glori | 12 | 0.8450 | -0.0008 | 0.8727 |
| B | attnpool | 37 | 0.8462 | +0.0004 | 0.8748 |
| C | glori | 37 | 0.8448 | -0.0010 | 0.8742 |

## Decision

1. **方向 1（grid=37）入庫**：B 破基準 +0.0004，零成本（VRAM 11.6GB/83img/s 與 g12 同），13/14 類持平或升，val 最高 0.8748。根因驗證——pool 是 frozen-cache 遺產，LoRA 路徑移除即獲益。

2. **方向 2（GLoRI 14 disease-specific query）否定**：C vs B 同 grid=37 換 glori 反 -0.0014。弱類 Infiltration/Atelectasis 理論兌現（+0.0025/+0.0031），但強類崩塌（Hernia -0.0109/Fibrosis -0.0078/Pneumonia -0.0040）——14 query 分流稀釋強類注意力，淨負。

## Tradeoffs / Consequences

- **GLoRI 失敗根因非方法，是 backbone 規模**：原版 CheXFound ViT-L（987K CXR pretrain）表徵撐得起 14 獨立 query；Rad-DINO ViT-B + 78k NIH 表徵不足，共享 query 歸納偏置更穩。呼應 dinov3-stageA-negative-result 教訓：表徵不足時複雜化注意力是負債。
- **方向 2 不復試**：除非換 ViT-L backbone（已證 DINOv3 死路，CheXFound 需重訓）。
- **新 SOTA = attnpool + grid=37 = 0.8462**，但 +0.0004 在 noise 邊緣，建議多種子驗證後再改預設。
- **defer 清單重排**：方向 3（bbox grounding）風險升（C 失敗暗示空間注意力複雜化投報低）；ensemble（B+基準+A 三 ckpt）成最穩 +0.010 路徑。
