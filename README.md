# chest-xray-radlora — 凍結 Rad-DINO + LoRA 的胸部 X 光 14 類多標籤分類

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![CI](https://github.com/NextBai/chest-xray-radlora/actions/workflows/ci.yml/badge.svg)](https://github.com/NextBai/chest-xray-radlora/actions/workflows/ci.yml)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/radlora-chestxray14)

**English version:** [README.en.md](README.en.md)

> **僅研究用途・非醫療器材・不得用於臨床診斷。** 本倉為學術研究成果與消融紀錄，
> 未經放射科醫師盲評，亦未經任何監管單位審查。

---

## 1. 摘要 / Abstract

胸部 X 光的自動異常判讀長期受制於兩個問題：大型醫療視覺基礎模型難以微調（顯存與過擬合），
以及 NIH ChestX-ray14 的多標籤標籤由報告 NLP 抽取、雜訊高。本專案以凍結的
`microsoft/rad-dino`（ViT-B/14，86M）為視覺編碼器，只在 attention 與 MLP 的線性層上注入
LoRA（rank 16，訓練參數佔基座 3.08 %），搭配單一可學 query 的 attention-pooling 分類頭，
在保留全解析度 37×37 patch tokens 的設定下，於官方 NIH test（**image-level，n = 25,596**）
得到 **macro 平均 AUROC 0.8462**（micro 0.8845），較凍結 attention-pool 基線 0.8295 提升
**+0.0167**（來源：`cache/results/eval_reproduce.json`、`lora_ab_B_attnpool_g37.json`，
重建指令見 [`docs/reproduction.md`](docs/reproduction.md)）。

**English.** Frozen Rad-DINO ViT-B/14 + rank-16 LoRA on the linear layers (3.08 % of base
parameters) + a single-query attention-pooling head, keeping the full 37×37 patch grid.
On the official NIH test split (**image-level, n = 25,596**) this reaches **macro mean AUROC
0.8462** (micro 0.8845), i.e. **+0.0167** over the frozen attention-pooling baseline of
0.8295.

---

## 2. 重點成果 / Key Results

- **重建 0.8462 test macro AUROC**（image-level，官方 NIH test n = 25,596，seed 42），
  以 `best.pt` 重跑得全精度 **0.8461682051163447**，與同 run 訓練端記錄的
  `test_mean_auc` 逐位相同；−0.00003 只出現在跟四捨五入值 `target_auc` 0.8462 的比較上，
  屬四捨五入差而非數值抖動。來源：`eval_reproduce.json` 與
  `lora_ab_B_attnpool_g37.json`（兩份 JSON 都含 per-image 陣列，未隨倉發布，
  欄位值原封引用在 [`docs/results.md`](docs/results.md) §2）。
- **完成 11 組消融與對照**，含 4 條明確失敗路線（GLoRI 14-query head、teacher soft-label、
  DINOv3 ViT-L 骨架、ONNX/OpenVINO 移植），全部附數值與判定。來源檔清單見
  [`docs/results.md`](docs/results.md) §6、§11。
- **拆出 14 類 per-class AUROC 與 Youden 閾值**：強類 Emphysema 0.9548、Pneumothorax 0.9092
  對照弱類 Infiltration 0.7148、Pneumonia 0.7575，並說明差距來自病灶瀰漫度與標籤雜訊。
  來源：`eval_reproduce.json: per_class`。
- **診斷出 NLP 標籤天花板**：訓練集各類噪音陽性率與 test AUROC 相關 **−0.697**，
  標籤修正反事實估算可達 0.9445，據此決定封存成績而非繼續堆結構。來源：
  `nlp_ceiling_verify.json`、`docs/adr/ADR_nlp_ceiling_archive.md`。
- **量化外部重抽包的資料洩漏效應**：5,606 張中 77 % 已被訓練／驗證看過（SEEN 0.9090），
  真正常規 hold-out 子群只有 **0.8117**（−0.032 vs NIH test）。來源：`eval_external_pack.json`、
  [`docs/results.md`](docs/results.md) §9。
- **維持可交付的軟體品質**：公開發布樹 `pytest` 9 passed、推論端 33 passed、
  `python -m compileall -q .` exit 0（詳見 §6）。

**English.** Six headline claims, each tied to a named artifact: reproduced 0.8462
(0.8461682051163447 at full precision — digit for digit the training record's
`test_mean_auc`), 11 ablations including 4 documented failures, the full per-class AUROC /
Youden spread with its mechanism, the −0.697 label-noise correlation that stopped the
architecture arms race, and a measured 0.0973 seen-vs-held-out leakage gap on an external
resample pack.

---

## 3. 架構 / Architecture

```mermaid
flowchart LR
  RAW["原始影像 / raw PNG<br/>NIH ChestX-ray14 1024²"]
  SPLIT["病人不重切分 / patient-disjoint split<br/>GroupShuffleSplit by PatientID"]
  PRE["前處理 / preprocess<br/>518² · CXR 正規化 0.5307/0.2583"]
  BB["凍結編碼器 / frozen encoder<br/>Rad-DINO ViT-B/14 · 86M"]
  LORA["LoRA 微調 / adapters<br/>r16 · all-linear · 2.65M trainable"]
  POOL["patch 網格 / patch grid<br/>37×37 tokens（丟棄 CLS）"]
  HEAD["分類頭 / head<br/>AttentionPoolProbe 768→512→14"]
  PROB["14 類機率 / probabilities"]
  YOU["Youden 閾值 / thresholds<br/>→ 二值判定 + P/R/F1"]

  RAW --> PRE --> BB
  RAW --> SPLIT --> BB
  BB --- LORA --> POOL --> HEAD --> PROB --> YOU
```

三個設計決定（依據與張量形狀見 [`docs/architecture.md`](docs/architecture.md)）：

1. **先凍結、再注入 LoRA**：基座全部 `requires_grad=False`，只訓練 q/k/v/o/fc 上的低秩矩陣
   與分類頭；因此單卡 bs16 只用 6.77 GB VRAM、104 img/s。
2. **丟掉 CLS、保留 patch 空間性**：CLS 線性探針只有 0.8024，改吃 patch tokens 的
   attention pooling 直接到 0.8295（+0.0271）。
3. **grid 37 而非 12**：池化是 frozen-cache 時代遺產，LoRA 路徑移除池化即零成本小勝
   （+0.0004，但已在單種子噪聲邊緣，見 §8）。

**English.** Freeze-then-inject LoRA (6.77 GB VRAM at bs16), drop CLS in favour of patch
tokens (+0.0271 over the CLS MLP probe), and stop pooling the 37×37 grid (a frozen-cache
legacy) for a noise-edge +0.0004 that is labelled as such.

---

## 4. 結果表 / Results

### 4.1 Per-class 指標

評估協定：**官方 NIH test split、image-level、14 類 AUROC 的算術平均（macro）**、
n = 25,596、seed 42、bf16 推論；二值化採每類 Youden's J。來源 `cache/results/eval_reproduce.json`。
完整表格（含 Precision/Recall/陽性數）與微分說明見 [`docs/results.md`](docs/results.md) §3。

| 類別 | AUROC | Youden 閾值 | F1 | 陽性數 |
| --- | --- | --- | --- | --- |
| Emphysema | 0.9548 | 0.235 | 0.466 | 1,093 |
| Hernia | 0.9482 | 0.081 | 0.104 | 86 |
| Pneumothorax | 0.9092 | 0.264 | 0.511 | 2,665 |
| Cardiomegaly | 0.9061 | 0.163 | 0.279 | 1,069 |
| Edema | 0.8678 | 0.193 | 0.189 | 925 |
| Mass | 0.8576 | 0.307 | 0.383 | 1,748 |
| Effusion | 0.8483 | 0.355 | 0.556 | 4,658 |
| Nodule | 0.8204 | 0.271 | 0.277 | 1,623 |
| Pleural_Thickening | 0.8182 | 0.222 | 0.197 | 1,143 |
| Atelectasis | 0.8068 | 0.320 | 0.404 | 3,279 |
| Consolidation | 0.7725 | 0.258 | 0.233 | 1,815 |
| Pneumonia | 0.7575 | 0.160 | 0.085 | 555 |
| Infiltration | 0.7148 | 0.412 | 0.487 | 6,112 |
| **macro 平均** | **0.8462** | — | — | 25,596 張影像 |

微平均 AUROC（N×14 展開）為 **0.8845**；同 run 驗證集（n = 8,536）峰值 **0.8748 @ epoch 3**。

**English.** Sorted by AUROC to expose the 0.71–0.95 spread. Micro-AUROC 0.8845; the
validation peak of 0.8748 @ epoch 3 comes from the same run
(`lora_ab_B_attnpool_g37.json`).

---

### 4.2 演進鏈 / How the number was built

| 配置 | TEST macro AUROC | 來源檔 |
| --- | --- | --- |
| Linear probe（frozen CLS） | 0.7950 | `validation_report.json` |
| MLP probe（frozen CLS） | 0.8024 | `attnpool_compare.json` |
| Frozen + attention-pool（g12） | 0.8295 | `attnpool_compare.json` |
| LoRA r16 qv + cosine | 0.8421 | `lora_r16_qv_cosine.json` |
| LoRA r16 all-linear | 0.8433 | `lora_r16_all_cosine.json` |
| + 臨床安全增強 | 0.8458 / 0.8459（重跑） | `lora_r16_all_aug{,_v2}.json` |
| **+ grid 37（生產）** | **0.8462** | `lora_ab_B_attnpool_g37.json` |
| GLoRI head（g12 / g37） | 0.8450 / 0.8448 → 否定 | `lora_ab_A_glori_g12.json`、`lora_ab_C_glori_g37.json` |
| DINOv3 ViT-L frozen（消融） | 0.7923 → 負結果 | `dinov3_attnpool_g12.json` |

**English.** The full ladder, including the two rejected branches. Every row is a shipped
evaluation script's output; the JSONs are research artifacts (see §8 and
[`docs/results.md`](docs/results.md) §11).

---

## 5. 快速開始 / Quick Start

```bash
# 1) 安裝依賴（Python 3.12；訓練側需 CUDA 12.8 軌的 torch）
git clone https://github.com/NextBai/chest-xray-radlora.git
cd chest-xray-radlora
bash scripts/00_install.sh          # 或 pip install -r requirements.txt

# 2) 取得權重（Hugging Face CLI 一行）
pip install -U "huggingface_hub[cli]"
hf download LawrenceBai/radlora-chestxray14 best.pt --local-dir cache/ckpt/r16_all_aug_g37

# 3) 執行：測試免 GPU；推論與評估需 GPU + 已授權的 NIH 資料
pytest                                              # 預期 9 passed
python infer.py --image /path/to/your_cxr.png       # 自備影像（倉內不附示範圖）
python scripts/eval/eval_reproduce.py --limit 64    # 縮量煙霧
```

資料取得方式與授權見 [`docs/dataset-sources.md`](docs/dataset-sources.md)；
完整訓練與評估流程見 [`docs/reproduction.md`](docs/reproduction.md)。

**English.** Three copy-paste blocks: install, fetch weights, then run tests (CPU) or
inference/evaluation (CUDA + your own authorized NIH images and your own image file —
no sample image ships with the repo).

---

## 6. 測試與 CI / Testing & CI

| Suite | 指令 | 實測結果 | 涵蓋 |
| --- | --- | --- | --- |
| 訓練端（torch-free） | `pytest` | **9 passed** | `tests/test_smoke.py` 8 項＋`tests/test_url_allowlist.py` 1 項：14 類數量與順序、正規化常數 0.5307/0.2583、骨幹離線 fallback 存在、關鍵超參、`src/**/*.py` 語法、倉內無 Coding Agent 檔、倉內 GitHub／Hugging Face 連結只走白名單 |
| 推論端 | `cd inference/webapp && pytest` | **33 passed** | 設定常數、診斷書 14 類中英對照與渲染、斷路器三態與重試（20 項）、語言守衛、橋接測試 |
| 全樹編譯 | `python -m compileall -q .` | **exit 0** | 所有 Python 檔案 |

以上以 **Python 3.12** 於**已移除資料與權重的公開發布樹**實測。`test_inference_bridge.py`
的 2 項測試需要 torch **與**實際權重，由 `inference/webapp/tests/conftest.py` 在兩者缺一時
以 `collect_ignore_glob` **跳過而非失敗**，因此 33 passed 不含橋接測試；在具備 torch 與權重的
研究環境中才會實際執行。CI（`.github/workflows/ci.yml`）分兩個 job：
`core` 只裝 pytest 跑 `compileall` + 訓練端，接著跑**繁體字形閘門**
（`python tools/zh_variant_scan.py`，掃全倉 `.md`／`.py`／`.mmd`／`.yml` 等文字檔，
發現簡體字形即 exit 1）；`inference` 額外安裝 CPU 版 torch 與
numpy/pillow/requests 跑推論端。

**English.** 9 core tests, 33 inference tests, `compileall` clean — measured on Python 3.12
against the published tree that intentionally carries no data or weights. Because the
public tree has no weights, the two bridge tests are *skipped by design* (conftest), so the
33 figure excludes them; they only run where torch and a checkpoint are both present.

---

## 7. 資料授權 / Data Licensing

NIH ChestX-ray14 的影像與標籤、Rad-DINO 基礎權重皆受各自條款約束，`cache/` 下的 per-image
衍生陣列亦屬受管控資料的副產品，因此**一律不隨倉庫發布**；程式碼 MIT、權重走 Hugging Face、
資料由你向 NIH 自行申請。細節與重建路徑見 [`docs/dataset-sources.md`](docs/dataset-sources.md)。

**English.** Images, labels and the base Rad-DINO weights are governed by their own terms,
and per-image prediction arrays are controlled-data derivatives — nothing ships in Git.
Code is MIT, weights live on Hugging Face, and the dataset is yours to request from NIH.

---

## 8. 限制與免責 / Limitations & Disclaimer

1. **非臨床**：本專案為研究產出，**不是醫療器材**，未經放射科醫師盲評、無外部醫院資料、
   無前瞻性設計；任何輸出**不得用於診斷、篩檢或醫療決策**。推論展示產生的「診斷書」是
   **模擬文件**（醫師與醫院欄位刻意空白佔位），不得作為證明。
2. **天花板來自標籤**：NIH14 標籤由報告 NLP 抽取。測量結果（`nlp_ceiling_verify.json`：
   噪音率與 AUROC 相關 −0.697；標籤修正反事實 0.9445）顯示瓶頸在標籤而非模型，
   因此 0.8462 應讀作「對 NLP 標籤的擬合度」。反事實值**不可**與文獻準確度相比。
3. **可重現性界線**：單種子為主（僅同配置重跑一組，差 0.0001）；headline 相對上一代的
   增益 **+0.0004 在噪聲邊緣**，原始 ADR 已註明需多種子驗證。評估產物 JSON／NPZ 與圖表
   未隨倉發布，故本倉數字屬「作者記錄、持有資料者可重跑複評」。消融中 DINOv3、teacher
   soft-label、cleanlab 三條路線的產生腳本已歸檔、未隨公開版發布。
4. **無法在 CPU 重現**：訓練、`infer.py` 與 WebAPP 皆硬 `DEVICE = "cuda"`；全量訓練需
   RTX 5090 等級卡（實測 5,290 s、6.77 GB VRAM）。無公開線上 Demo（免費 CPU Space 承載不了）。
5. **文獻對比未複查**：Rad-DINO linear probe 0.8354、Ark+ 0.8443、leaderboard 0.8580
   屬作者筆記中的引用值，本次文件整理未查證原始來源（`docs/results.md` §10）。
6. **泛化受限**：外部重抽包的常規 hold-out 子群只有 0.8117，且該包仍與 NIH 官方 test
   重疊，因此**不是**獨立外部驗證（`docs/results.md` §9）。

**English.** Six binding limits: no clinical validation (and the certificate is a simulated
document); a label-noise ceiling that reframes what 0.8462 means; single-seed ablations with
a noise-edge headline gain and unshipped evaluation artifacts; a hard CUDA dependency with no
hosted demo; literature comparisons that were not re-verified in this documentation pass; and
a held-out subset at 0.8117 that is still not independent external validation.

---

## 9. 引用、角色與授權 / Citation, Roles & License

```bibtex
@misc{bai2026radlorarachestxray14,
  title  = {Rad-DINO LoRA for Multi-label Chest X-ray Abnormality Classification (NIH ChestX-ray14)},
  author = {Bai, Lawrence and others},
  year   = {2026},
  note   = {Research code and documentation; preprint/thesis material not yet formally published},
  url    = {https://github.com/NextBai/chest-xray-radlora}
}

@article{perez-garcia2025rad-dino,
  title  = {Exploring scalable medical image encoders beyond text supervision},
  author = {P{\'e}rez-Garc{\'i}a, Fernando and Sharma, Harshita and Bond-Taylor, Sam and others},
  journal = {Nature Machine Intelligence},
  year    = {2025},
  doi     = {10.1038/s42256-024-00965-w},
  note    = {Rad-DINO backbone; arXiv:2401.10815}
}

@inproceedings{wang2017chestxray8,
  title     = {ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on
               Weakly-Supervised Classification of 14 Pathologies},
  author    = {Wang, Xiaosong and Peng, Yifeng and Lu, Le and others},
  booktitle = {CVPR},
  year      = {2017},
  note      = {NIH ChestX-ray14 labels}
}
```

**作者角色**：本倉的實驗設計、訓練、評估、消融與文件皆由作者本人（GitHub: `NextBai`，
Hugging Face: `LawrenceBai`）執行與負責；開發過程使用 AI 輔助工具協助檔案重構與文字潤飾，
但所有數值均由本人與倉內腳本／結果檔案核對後撰寫，失敗分支亦照實記錄。

**授權**：程式碼與文件採 [MIT](LICENSE)。此授權**不涵蓋** NIH ChestX-ray14 影像與標籤、
`microsoft/rad-dino` 基礎權重，以及 `facebook/dinov3-*`（gated 條款）。上游說法不一致：
`microsoft/rad-dino` 在 Hugging Face Hub 隨倉附的是 MIT `LICENSE`（2026-12-01 查證），但
Microsoft 的 Azure ML 模型目次把同一權重標示為僅研究用途；本倉採較嚴立場，一律以**僅研究用途**
發布，衍生 checkpoint 亦沿用此條件。

**English.** Authorship: experiments, training, evaluation, ablations and documentation are
performed by the author (NextBai / LawrenceBai); AI tooling assisted with refactoring and
prose, while every reported number was checked against in-repo scripts and result artifacts,
including the failures. License: MIT for code and docs only — it does not extend to NIH
images/labels, the Rad-DINO base weights or gated DINOv3. `microsoft/rad-dino` ships an MIT
`LICENSE` on the Hub (checked 2026-12-01) while Microsoft's Azure ML catalogue calls the same
weights research-only; this repo takes the stricter reading and publishes everything as
research use only, a condition the derived checkpoint inherits.

---

## 附錄：文件索引 / Documentation index

| 檔 | 內容 |
| --- | --- |
| [`docs/architecture.md`](docs/architecture.md) | 雙語架構與資料流、張量形狀、WebAPP 設計、sm_120 守則 |
| [`docs/results.md`](docs/results.md) | 指標口徑、per-class 表、消融、失敗分支、可信度界線 |
| [`docs/reproduction.md`](docs/reproduction.md) | 環境、下載權重、建快取、訓練、評估、測試與排錯 |
| [`docs/dataset-sources.md`](docs/dataset-sources.md) | 資料與權重授權、排除清單、免責聲明 |
| [`inference/README.md`](inference/README.md) | 推論展示側啟動說明 |
| `docs/adr/`、`docs/blueprints/` | 歷史決策紀錄與設計藍圖（含當時路徑與編號） |
