# ADR: LoRA 訓練路徑 L3 重構 — 魯棒性 + 效能最佳化

> 歷史決策快照（2026-06-29，公開版 2026-12-01 校正）。重構前腳本採時間編號
> （`07_train_lora.py`、`10_profile_vram.py`、`11_preprocess_lora_cache.py`），
> 現行路徑見下方括註與 `docs/architecture.md`。數值皆可比對到
> `cache/results/` 內的結果檔（不在倉內，可用本倉腳本重建，見 `docs/reproduction.md`）。

- **Date**: 2026-06-29
- **Status**: Accepted
- **Related Blueprint**: `docs/blueprints/active/blueprint_lora.mmd`, `docs/blueprints/active/blueprint_perf_opt.mmd`
- **Supersedes**: 舊 `07_train_lora.py`（現 `scripts/train/train_lora.py`；舊版無 checkpoint、grad-ckpt 強制開、即時載圖）

## Context（背景與根因）

舊 LoRA 全量實驗（all-linear+cosine 5ep）於 ep4 batch 3200 崩潰：
`c10_cuda_check_implementation` + `CUDAPluggableAllocator` unhandled exception，進程 terminate。

**關鍵觀察**：崩潰時 VRAM 穩定 2.5GB（32GB 中），**非 OOM**。排除顯存不足後，根因診斷為設計缺陷 + 效能缺口疊加：

1. **無 per-epoch checkpoint**：舊腳本只在 5 epoch 全跑完後才寫結果檔（該次崩潰 run 的檔案未保留），best state_dict 存在記憶體（`best["bb"]`, `best["hd"]`）。崩潰即全丟——崩潰前那次運行的 ep1–3 val 約 0.8695→0.8718（作者當時的螢幕記錄，無隨倉證據檔），無法 resume。重跑後的同配置 `cache/results/lora_r16_all_cosine.json` 為 ep0→ep3 val 0.8627→0.8716、best@ep3。
2. **grad-ckpt 不必要**：舊腳本強制 `gradient_checkpointing_enable`，但 LoRA 路徑 VRAM 只用 2.5GB。grad-ckpt 是 OOM 對策，此場景下純粹是 recompute 開銷（~2x 慢），且 `use_reentrant=False` 的 activation recompute 在 sm_120 + torch 2.11 長跑（ep4, ~45min）是崩潰嫌疑。
3. **CPU 瓶頸**：即時載圖（1024² PNG 解碼 + aspect-resize 518）每 epoch 重做，全量 78k 時 CPU-bound。
4. **bs=16 GPU 利用率低**：但實測 bs≥48（19.8-26GB）allocator 碎裂 thrashing → 3-6 img/s 災難。

## Options（方案比較）

### 決策 1：grad-ckpt on vs off

| | grad-ckpt ON | grad-ckpt OFF |
|---|---|---|
| VRAM（bs16）| 6.77 GB | 6.77 GB |
| img/s | 82 | 104（warm）|
| recompute 開銷 | 有 | 無 |
| 崩潰嫌疑 | 有（長跑）| 無 |

**實測依據**（`scripts/tools/profile_vram.py` → `cache/results/vram_profile.json`）：peft+Dinov2 配置下 on/off **VRAM 完全相同**（bs16=6.77GB / bs32=13.28GB 一致）。grad-ckpt 在此配置不省 VRAM，只增 recompute（82.1 vs 103.8 img/s）。

**Decision**: OFF（預設）。`--grad_ckpt` flag 保留可開。

### 決策 2：CPU 瓶頸解法 — 離線快取 vs 即時載圖

| | 即時載圖（舊）| 離線 518² uint8 快取 |
|---|---|---|
| 每 epoch PNG 解碼+resize | 重做 | 0（離線一次）|
| runtime 成本 | load+decode+resize+norm | load+norm |
| DataLoader 吞吐 | ~25-59 img/s（CPU-bound）| 554 img/s（warm）|
| 磁碟 | 0 額外 | +21GB NVMe |
| bit-exact | baseline | diff=0.0 vs `prepare_for_rad_dino` ✓ |

**Decision**: 離線快取（`scripts/data/preprocess_lora_cache.py` + `NIHLoraCachedDataset`）。bit-exact 驗證通過 → 與舊 qv 基線 0.8378 可比。

### 決策 3：Batch size

| bs | VRAM | img/s | 風險 |
|---|---|---|---|
| 16 | 6.77 GB | 122（訓練即時觀測）| 安全，與 baseline 可比 |
| 32 | 13.28 GB | 85 | 安全，但動態改變需 LR 重調 |
| 48 | 19.81 GB | 79 | allocator 近上限 |
| 64 | 26.31 GB | 3-6 | thrashing 災難 |

**Decision**: bs=16（與 qv baseline 0.8378 同配置，結果可直接比較；VRAM 6.77GB 最安全）。

### 決策 4：魯棒性機制

**Decision**: per-epoch checkpoint + `--resume` + emergency.pt。
- 每 epoch 寫 `cache/ckpt/{tag}/{best,latest}.pt` + `history.json`。
- `--resume` 從 latest.pt 續跑（LoRA + head + opt + scheduler + RNG）。
- RNG state 用 bytes 序列化（torch 2.11 `set_rng_state` 拒非 fresh CPU ByteTensor；tensor 直存經 load+map_location 會壞）。
- CUDA RuntimeError → emergency.pt + 退出（崩潰只失 in-progress epoch）。
- per-epoch result JSON 重寫（status in_progress→final）。

## Decision（最終決策）

**配置定案**：bs=16, grad-ckpt off, cache on, drop_last=True, prefetch_factor=4, cosine warmup（warmup_frac=0.05）, 5 epochs。

**驗證閘口**：smoke（--limit 100, 2ep, 含 resume 跨進程）全綠後才放行全量。

## Tradeoffs（取捨）

- **離線快取代價**：+21GB NVMe + 前置 ~5min 離線產生。但 NVMe 非瓶頸（已驗證），且訓練省下的時間遠超前置成本。bit-exact 保證無精度風險。
- **grad-ckpt OFF 代價**：若未來 bs 拉大或 target 擴充導致 VRAM 不足，需重新開啟。`--grad_ckpt` flag 保留彈性。
- **bs=16 代價**：GPU 利用率非最高（但 122 img/s 已 GPU-bound，DataLoader 554 img/s 遠超）。更大 bs 需重調 LR 且與 baseline 不可比。
- **checkpoint 代價**：每 epoch 寫 33MB checkpoint（~1s），可忽略。

## Consequences（後果與影響）

### 正面
- **零崩潰**：兩組全量 5ep（qv + all-linear）皆完整跑完。
- **刷新紀錄**：qv 0.8421（`lora_r16_qv_cosine.json`）、all-linear 0.8433（`lora_r16_all_cosine.json`）（當時的本機最佳；後續 grid=37 為 0.8462。文獻對照 Ark+ 0.8443 屬未經本次查證的引用）。
- **可 resume**：未來任何崩潰可從最新 epoch 續跑，不再全丟。
- **cosine schedule 達成目標**：best@ep3（舊 constant lr best@ep1），late-epoch 持續改善。
- **訓練邏輯健康**：122 img/s 穩態、VRAM 6.8GB、GPU 98%/527W 滿載。

### 負面/待觀察
- **torch 2.11 + sm_120 長跑穩定性根因未 100% 確認**：grad-ckpt 是嫌疑已移除，5ep 零崩潰佐證，但更長訓練（>5ep）仍可能觸發。per-epoch ckpt 為保險。
- **all-linear 比 qv 僅 +0.0012**：per-class 互有勝負（all 在 Hernia/Pneumonia/Edema 勝；qv 在 Fibrosis/Infiltration 略優）。是否值得多 25min 視生產取捨。

## References（參考）

- 結果檔: `cache/results/lora_r16_qv_cosine.json` (0.8421), `cache/results/lora_r16_all_cosine.json` (0.8433)
- VRAM 實測: `cache/results/vram_profile.json`（`scripts/tools/profile_vram.py` 產生）
- 藍圖: `docs/blueprints/active/blueprint_perf_opt.mmd`、`docs/blueprints/active/blueprint_lora.mmd`
- peft grad-ckpt 官方文件: `use_reentrant=False` 為非 QLoRA 現代預設
- 現行數彙總與可信度界線: `docs/results.md`
