# 架構與資料流 / Architecture & Data Flow

本檔描述倉庫內**實際存在**的程式路徑與張量形狀，每個組件都標出來源檔名。
數值的定義與出處規則見 [`docs/results.md`](results.md)，環境與指令見
[`docs/reproduction.md`](reproduction.md)。

> **僅研究用途**：本專案為學術驗證產出，**非醫療器材**，不得使用於臨床診斷、
> 篩檢或任何醫療決策。

**English.** This document describes only code paths and tensor shapes that exist in
this repository; every component cites its source file. Metric definitions live in
`docs/results.md`, environment and commands in `docs/reproduction.md`. **Research use
only — not a medical device, not for clinical diagnosis.**

---

## 1. 兩個獨立的執行面 / Two execution planes

| 面 | 目錄 | 依賴 | 用途 |
| --- | --- | --- | --- |
| 訓練與評估 | `src/`、`scripts/`、`infer.py`、`tests/` | torch、transformers、peft、CUDA | NIH14 14 類多標籤分類：LoRA 微調、評估、消融 |
| 推論展示 | `inference/webapp/` | flask、flask-socketio、requests、本機 Ollama | 上傳 → 推論 → 本地 VLM 產生「模擬診斷書」 |

**English.** The repository holds two planes. The training/evaluation plane
(`src/`, `scripts/`, `infer.py`) owns the model, the LoRA fine-tuning loop and all
evaluation scripts. The demo plane (`inference/webapp/`) is a local Flask + Socket.IO
app that reuses `infer.py` and calls a locally running Ollama server. The two planes
share no runtime state; the demo reads the training plane through a resolved root path.

倉庫刻意**不含**資料集與權重（授權與體量因素），取得方式見
[`docs/dataset-sources.md`](dataset-sources.md)。

**English.** Datasets and weights are deliberately excluded from Git (licensing and
size); see `docs/dataset-sources.md`.

---

## 2. 訓練側資料流 / Training-side data flow

```mermaid
flowchart LR
  RAW["原始影像 / raw PNG<br/>NIH-chest-xray/images_*.zip<br/>1024×1024 灰階"]
  CSV["標籤檔 / labels<br/>Data_Entry_2017.csv"]
  SPLIT["分割 / split<br/>labels.assign_splits<br/>+ patient_disjoint_train_val"]
  PRE["前處理 / preprocess<br/>preprocess.prepare_for_rad_dino<br/>518×518 · /255 · mean=std 0.5307 · std 0.2583"]
  CACHE["離線快取 / offline cache<br/>data/preprocess_lora_cache.py<br/>cache/lora_imgs 518² uint8"]
  BB["凍結編碼器 / frozen backbone<br/>models/backbone.RadDinoLoRA<br/>microsoft/rad-dino ViT-B/14, 86M"]
  LORA["LoRA 分支 / adapter<br/>r=16 α=16 dropout 0.1<br/>qv 或 all-linear"]
  POOL["網格池化 / grid pooling<br/>丟棄 CLS → 37×37 patch<br/>adaptive_avg_pool2d(grid)"]
  HEAD["分類頭 / head<br/>models/head.AttentionPoolProbe<br/>1 query · 8-head SDPA · MLP 768→512→14"]
  SIG["14 類機率 / sigmoid probs"]
  THR["閾值 / thresholds<br/>Youden's J（eval_reproduce.py）"]
  OUT["輸出 / output<br/>per-class AUROC · P/R/F1 · figures"]

  RAW --> PRE
  CSV --> SPLIT
  PRE --> CACHE --> BB
  SPLIT --> BB
  BB --- LORA
  LORA --> POOL --> HEAD --> SIG --> THR --> OUT
```

### 2.1 載入與分割 / Loading and splitting

`src/data/labels.py` 讀 `Data_Entry_2017.csv`（`Image Index`、`Finding Labels`、
`Patient ID` 等欄位），以官方 `train_val_list.txt` / `test_list.txt` 標記
`trainval` / `test` / `ignore`（`assign_splits`），再用
`sklearn.model_selection.GroupShuffleSplit`（`groups=pid`、`test_size=0.10`、
`random_state=42`）把 **trainval 依病人** 重切為 train / val，避免同病人影像跨分割。
`check_patient_leakage()` 用於核對官方 trainval 與 test 的病人重疊。

實測規模（來源 `cache/results/validation_report.json`，該檔為本機評估產物、未隨倉發布）：
train 77,988 / val 8,536 / test 25,596，trainval 共 86,524 張。

**English.** The official test list is kept as-is; only the trainval pool is re-split by
`Patient ID` (`GroupShuffleSplit`, 10 % validation, seed 42) so that a patient never
appears in both train and val. `check_patient_leakage()` reports official trainval↔test
patient overlap; its numeric output is not part of a shipped artifact, so no overlap
count is claimed here.

### 2.2 前處理 / Preprocessing

`src/data/preprocess.py: prepare_for_rad_dino()` — 灰階載入 → 複製為 3 通道 →
aspect-preserving resize + pad 至 **518×518** → /255 → 以 CXR 專用常數正規化
（mean = std 通道 `0.5307`，std `0.2583`，見 `src/config.py:53-55`）。
**CLAHE、肺區 mask、per-image z-score 在此路徑預設關閉**（`config.py:107-109`），
因為對凍結編碼器而言這些增強等於 domain shift；程式碼仍保留開關，供 from-scratch 支線使用。

**English.** CLAHE / lung-mask / per-image z-score are OFF on the frozen-encoder path
because they act as domain shift; the toggles remain available for the from-scratch path.

### 2.3 離線快取 / Offline cache

`scripts/data/preprocess_lora_cache.py` 把全量影像轉成 518×518 uint8 PNG
（`cache/lora_imgs/{train,val,test}/`，約 21 GB），訓練時由
`src/data/dataset.py: NIHLoraCachedDataset` 直接讀取。這一步把每個 epoch 重複的
PNG 解碼 + resize 移出訓練迴路；實測梯度由 CPU-bound 轉為 GPU-bound
（吞吐與 VRAM 數值見 `docs/results.md` §7）。若快取缺失，`scripts/train/train_lora.py`
會明確報錯並中止，可用 `--no-cache` 回到即時載圖路徑。

**English.** The cache removes per-epoch decode/resize from the training loop. Missing
cache aborts with an explicit message; `--no-cache` falls back to live PNG loading.

---

## 3. 模型組件 / Model components

### 3.1 骨幹：Rad-DINO + LoRA

`src/models/backbone.py: RadDinoLoRA`

1. `_load_pretrained()` 依 **三級 fallback** 載入 `microsoft/rad-dino`
   （ViT-B/14、patch 14、hidden 768、約 86M 參數、SSL 預訓練）：
   環境變數 `CXR_RAD_DINO_LOCAL` → 本機快取 `cache/models/rad-dino/` → Hugging Face 下載。
   `attn_implementation="sdpa"`、`dtype=bfloat16`、可選 `channels_last`。
2. **全部基座權重先凍結**（`requires_grad_(False)`），再交給 PEFT 注入低秩矩陣：
   `LoraConfig` 參數：`r=16`、`lora_alpha=16`、`lora_dropout=0.1`、`bias="none"`、
   `task_type="FEATURE_EXTRACTION"`。
3. `target_modules`：`"qv"` → `["query","value"]`（trainable **589,824**）；
   `"all"` → `"all-linear"`（q、k、v、o_proj、fc1、fc2；trainable **2,654,208**
   ≈ 基座的 3.08 %）。兩組數值來源：`cache/results/lora_r16_qv_cosine.json`、
   `lora_r16_all_cosine.json` 的 `backbone_trainable_params` 欄位。
4. `forward()`：`last_hidden_state[:, 1:, :]` 丟掉 CLS，依 `side = √n = 37` 還原成
   `[B, 768, 37, 37]`，再 `adaptive_avg_pool2d(grid, grid)` → `[B, grid², 768]`。
   `grid=37` 即不做池化（保留全解析度 patch tokens）。

**English.** Base weights are frozen **before** PEFT injection, so only LoRA adapters and
the head receive gradients. The CLS token is dropped and the 37×37 patch grid is pooled
to `grid×grid`; `grid=37` therefore means "no pooling".

`src/models/backbone_dinov3.py` 為 **消融支線**（`facebook/dinov3-vitl16-pretrain-lvd1689m`，
1024-d、gated 授權），與主線介面相同但 patch 偏移需扣掉 register tokens。該支線結果為負，
詳見 `docs/results.md` §6。

### 3.2 分類頭 / Heads

`src/models/head.py` 提供三個頭，訓練腳本用 `--head attnpool|glori` 切換：

| 類別 | 結構 | 角色 |
| --- | --- | --- |
| `AttentionPoolProbe` | 1 個可學 query → 8-head SDPA cross-attention（768-d）→ LayerNorm → MLP 768→512（GELU、dropout 0.4）→ 14 | **生產頭**；依權重形狀推算約 2.18M 參數 |
| `GLoRIProbe` | 14 個疾病專屬 query，每 query 輸出 1 logit（DETR 式） | **消融**，A/B 後否定（`docs/adr/ADR_glori_ab_result.md`） |
| `MLPProbe` | LayerNorm → 768→512→14 | 基線對照（frozen CLS） |

損失為多標籤 focal loss（`γ = 2.0`，無 alpha，`config.py:114`、`head.py` 的
`focal_loss`），並具備 soft-target 連續插值分支，供 teacher soft-label 實驗使用。

**English.** `AttentionPoolProbe` is the production head; `GLoRIProbe` (14 disease-specific
queries) was tested and rejected; `MLPProbe` is the frozen-CLS baseline. The loss is
multi-label focal loss with γ = 2.0, with an extra soft-target branch for the
teacher-label experiment.

### 3.3 訓練迴路 / Training loop

`scripts/train/train_lora.py`（預設值取自該檔 argparse）：

| 項目 | 預設 | 說明 |
| --- | --- | --- |
| `--batch` | 16 | 實測 VRAM 6.77 GB @ bs16；bs≥48 開始 allocator thrashing |
| `--epochs` | 5 | 生產配置 |
| `--lr` / `--wd` | 1e-4 / 1e-4 | AdamW |
| `--schedule` | cosine | `get_cosine_schedule_with_warmup`，`--warmup_frac 0.05` |
| `--lora_r` / `--lora_alpha` | 16 / 16 | 註：`src/config.py` 的 `LR=1e-3 / EPOCHS=20` 屬 linear-probe 支線，**非** LoRA 生產值 |
| `--target` | `qv` | 生產 SOTA 需顯式 `--target all` |
| `--grid` | 37 | A/B 後由 12 改為 37 |
| `--augment` | 關閉 | 開啟後套 `src/data/augment.py: safe_augment`（旋轉 ±15°、gamma 0.8–1.2、亮度 ±15；**禁垂直翻轉**，避免 dextrocardia 非生理影像），僅套 train split |
| `--grad_ckpt` | 關閉 | 實測 on/off VRAM 相同、只增 recompute |
| `--compile` | 關閉 | sm_120 上 backward 與 CUDA Graphs 衝突，見 §5 |

Checkpoint 策略（同檔）：每個 epoch 以 val mean AUROC 判斷是否覆寫
`cache/ckpt/<tag>/best.pt`；同時寫 `latest.pt`（含 optimizer / scheduler / RNG，可
`--resume`），CUDA `RuntimeError` 時寫 `emergency.pt` 後有序退出。訓練結束以 `best.pt`
重載後跑 test，並輸出 `cache/results/lora_<tag>.json`。tag 命名規則為
`r{rank}_{target}_{schedule}_{head}_g{grid}`。

**English.** Selection is by validation macro AUROC per epoch; `best.pt` / `latest.pt` /
`emergency.pt` cover crash recovery, and the final test pass reloads `best.pt`.

---

## 4. 評估腳本矩陣 / Evaluation scripts

| 腳本 | 產出 | 說明 |
| --- | --- | --- |
| `scripts/eval/eval_reproduce.py` | `cache/results/eval_reproduce.json`、`eval_reproduce.npz`、`cache/figs/*.png` | 重現 headline 指標並產生 5 張圖；per-class AUROC + Youden 閾值 + 2×2 計數 |
| `scripts/eval/validate_features.py` | `validation_report.json` | 分割規模、linear probe、embedding 幾何與檢索指標 |
| `scripts/eval/probe_mlp.py` / `probe_attnpool.py` | `probe_compare.json` / `attnpool_compare*.json` | 凍結基線對照（CLS+MLP vs patch+attention pool） |
| `scripts/eval/nlp_ceiling_verify.py` | `nlp_ceiling_verify.json` | 標籤噪音與 per-class AUROC 的相關性診斷 |
| `scripts/eval/eval_external.py` | `eval_external_pack.json` | 外部重抽包的 SEEN / HELD-OUT 分層評估（`--pack_dir` 或 `CXR_PACK_DIR`） |
| `scripts/eval/eval_supplementary.py` | 補充統計 | 讀 `eval_reproduce.npz` 做延伸分析 |
| `scripts/tools/profile_vram.py` / `npu_benchmark.py` | `vram_profile.json` / `npu_benchmark.json` | batch × grad-ckpt 掃描；ONNX/OpenVINO 移植可行性 |

多標籤的 confusion 探取「每類獨立 2×2」而非單一 argmax 矩陣：argmax 會破壞多標籤語意
（`eval_reproduce.py` 檔頭說明）。

**English.** Each class is treated as an independent binary problem at its Youden-optimal
threshold; a single 14-way argmax matrix would break multi-label semantics.

---

## 5. sm_120 工程守則 / Hardware guardrails

`src/config.py` 開頭以註解固化 RTX 5090（Blackwell，sm_120）+ CUDA 12.8 的守則：

- bf16 autocast（Blackwell 原生，不需 GradScaler）；`torch.set_float32_matmul_precision("high")`。
- 注意力用 PyTorch 原生 SDPA；sm_120 不支援 FlashAttention-4。
- `channels_last` + `cudnn.benchmark=True`（固定 518² 形狀有利 conv autotune）。
- **單卡、不使用 DDP**（sm_120 上曾 segfault）。
- **絕不安裝 xformers**（會把 torch 降版）。
- `torch.compile` 僅用 `mode="default"`（只融 kernel、不用 CUDA Graphs）；
  `reduce-overhead` / `max-autotune` 的 CUDA Graphs 與 head 的 LayerNorm backward 衝突。
- DataLoader `NUM_WORKERS = min(8, max(2, cpu_count-4))`、`PREFETCH_FACTOR = 4`：
   workers 過多會造成 CPU 搶佔，是早期 `--limit` 實驗跑飛的根因。

**English.** These are non-negotiable constraints learned from crashes on the actual
training card; the reasoning is inline in `src/config.py`.

---

## 6. 推論 WebAPP / Inference demo

```mermaid
flowchart LR
  UI["瀏覽器 / browser<br/>templates/index.html<br/>static/js/app.js"]
  UP["上傳 / upload<br/>POST /upload（≤16 MB, png/jpg/jpeg）<br/>每 IP 限流"]
  BR["模型單例 / bridge<br/>webapp/inference_bridge.py<br/>lazy-load + 暖啟"]
  CORE["推論核心 / core<br/>infer.py build_model + predict<br/>（沿用訓練側 src/）"]
  LLM["本地 VLM / Ollama<br/>webapp/llm_service.py<br/>POST /api/chat · images b64 · format schema"]
  RES["韌性層 / resilience<br/>ollama_resilience.py（circuit breaker + retry）<br/>ollama_status.py（背景健康檢查）"]
  TPL["模擬診斷書 / template<br/>diagnosis_template.py<br/>lesion_atlas.py（病灶位置知識）"]

  UI --> UP --> BR --> CORE --> LLM --> TPL --> UI
  RES -.守護.-> LLM
```

設計要點（皆可對應到檔名）：

1. **單一真源**：`inference_bridge.py` 直接 import 倉庫根的 `infer.py`，不複製推論邏輯，
   避免訓練側與展示側漂移。核心根目錄由 `config_webapp.py: _resolve_repo_root()` 解析：
   環境變數 `CXR_MODEL_PACK` → 同階 `nih-cxr-model-pack/` → 倉庫根，判定基準是該目錄存在
   `infer.py`（因此公開佈局不需任何本機絕對路徑）。
2. **韌性**：`ollama_resilience.py` 實作 CLOSED→OPEN→HALF_OPEN 斷路器（連續 3 次失敗開啟、
   30 秒後探測）與指數退避重試（最多 3 次）；`ollama_status.py` 以 15 秒週期 ping 後端。
3. **輸出守衛**：`llm_service.py` 攔截重複迴圈輸出，並檢查語言（要求繁體中文，學術名詞白名單放行）。
4. **反偽造設計**：`diagnosis_template.py` 與 `config_webapp.py` 的 `HOSPITAL` /
   `PHYSICIAN` 全部為**空白佔位**，不預填任何醫療機構或醫師資訊；產生的是
   **模擬文件**，僅供研究展示與列印排版驗證，不得作為任何醫療證明。
5. **零雲端金鑰**：目前設定為純本機 Ollama（`OLLAMA_URL` 與 `OLLAMA_MODEL` 可用環境變數覆寫），
   不需要任何 API key。`OLLAMA_MODEL` 的預設標籤是作者環境的模型名稱，
   實際可用模型以使用者本機 Ollama 為準。
6. **已知限制**：Flask-SocketIO 採 `threading` async mode，背景執行緒的定點投遞
   （`emit(to=sid)`）在該模式下失效，因此改採廣播——多視窗會互相收到進度事件，
   這在單人研究使用下可接受，多併發需改用 eventlet/gevent 並評估與 torch CUDA 的相容性。

**English.** The demo reuses `infer.py` as the single source of truth, guards the local
LLM with a circuit breaker / retry / health probe, sanitises free-form output with a
language-and-repetition guard, and renders a *simulated* certificate whose physician and
hospital fields are intentionally blank to prevent forgery. Broadcast-only progress events
are a known limitation of `threading` async mode.

---

## 7. 目錄結構 / Repository layout

```
chest-xray-radlora/
├── infer.py                     單張 CLI 推論
├── src/
│   ├── config.py                路徑、類別表、正規化、硬體守則（單點定義）
│   ├── data/                    labels / dataset / preprocess / augment / lung_mask
│   ├── models/                  backbone（Rad-DINO ± LoRA）/ backbone_dinov3 / head
│   ├── eval/                    probe / retrieval / geometry / projection / sampler / data
│   └── utils/checkpoint_hash.py 權重 SHA256 驗證
├── scripts/
│   ├── 00_install.(sh|bat)      依 OS 選 cu128 wheel
│   ├── train/train_lora.py      訓練進入點
│   ├── eval/                    見 §4 矩陣
│   ├── data/                    preprocess_lora_cache / extract_features / extract_patches
│   ├── tools/                   profile_vram / npu_benchmark
│   └── deliver/                 archive / package_final（本機成果打包）
├── tests/                       test_smoke.py（8 項）＋ test_url_allowlist.py（1 項 URL 白名單）
├── docs/                        本目錄：architecture / results / reproduction / dataset-sources
│   ├── adr/                     歷史決策紀錄（A/B 結果、效能重構、標籤天花板）
│   └── blueprints/active/       設計藍圖（Mermaid 原始檔）
└── inference/                   推論展示側
    ├── webapp/                  app.py / config_webapp / inference_bridge / llm_service / ...
    │   └── tests/               35 項測試來源（含 torch 橋接測試 2 項；缺權重時由
    │                            `conftest.py` 跳過，故公開樹實測 33 passed）
    └── docs/                    WebAPP 藍圖與決策紀錄
```

**English.** Layout of the public tree. Note what is *absent*: `cache/` (weights,
per-image prediction arrays, figure outputs), the dataset directory, and unpublished
manuscript material. `scripts/deliver/*` are local packaging helpers that reference those
excluded artifacts, so they only work in a fully provisioned research environment.

---

## 8. 歷史文件 / Historical design records

`docs/adr/` 與 `docs/blueprints/active/` 保留研究過程的決策紀錄與設計圖。**它們是當下
的歷史快照**，其中引用的腳本編號（例如 `07_train_lora.py`）、快取路徑與實驗代號可能是
重構前的名稱；現行路徑一律以本檔 §7 為準。原始素材中屬內部交接、工作區操作紀錄與含
本機路徑的文件已隨公開版移除（清單見公開流程報告）。

**English.** ADRs and blueprints are historical snapshots: script names and cache paths
they mention may predate the directory reorganisation. Section 7 is authoritative for the
current layout.
