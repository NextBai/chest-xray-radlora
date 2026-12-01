# 重現指南 / Reproduction Guide

目標：讓持有 NIH 授權與 CUDA GPU 的研究者，能從本倉重建 headline 指標
（test 25,596 張、macro AUROC 0.8462）。**訓練與完整評估無法在 CPU 環境重現**，
但測試、語法檢查與展示側的部分流程可以在一般筆電上跑。

> **僅研究用途，非醫療器材，不得用於臨床診斷。**

**English.** This guide targets a researcher who has NIH access and a CUDA GPU. Training and
full evaluation cannot run on CPU; the test suites, syntax checks and parts of the demo can.

---

## 1. 環境需求 / Requirements

| 項目 | 需求 | 依據 |
| --- | --- | --- |
| Python | 3.12（CI 以 3.12 驗證） | `requirements.txt`、`.github/workflows/ci.yml`、兩側 `Dockerfile` |
| GPU | NVIDIA RTX 5090 32 GB（sm_120）等級；實測 6.77 GB VRAM @ bs16 | `docs/results.md` §7 |
| CUDA | 12.8（cu128 wheel 軌） | `scripts/00_install.sh`、`Dockerfile` |
| torch | ≥ 2.11.0（sm_120 支援） | `requirements.txt` |
| 磁碟 | 原始影像 ~45 GB + 518² 訓練快取 ~21 GB | `docs/dataset-sources.md`、`scripts/data/preprocess_lora_cache.py` |
| RAM | 32 GB+ | 訓練側 README 建議值 |

`src/models/backbone.py`、`scripts/train/train_lora.py`、`infer.py` 與
`inference/webapp/config_webapp.py` 皆以 `DEVICE = "cuda"` 執行，**沒有 CPU fallback**：
`infer.py --check-deps` 在無 CUDA 時只印警告，實際推論仍會失敗。若你的卡不是
Blackwell（sm_120），`requirements.txt` 的版本下限仍適用，但 §8 的效能數字與
xformers / DDP 相關禁忌需自行重新量測。

**English.** There is deliberately no CPU fallback path — the training, single-image
inference and webapp all hard-code `DEVICE = "cuda"`. `--check-deps` only warns.

---

## 2. 安裝 / Install

```bash
# 建立虛擬環境（建議）
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 訓練側：依 OS 自動選擇 cu128 wheel 來源
bash scripts/00_install.sh        # Linux / macOS
scripts\00_install.bat            # Windows

# 或手動
pip install -r requirements.txt
```

**English.** The install helper picks the cu128 index per OS; plain `pip install -r
requirements.txt` also works if your torch already targets CUDA 12.8.

---

## 3. 取得資料 / Get the dataset

NIH ChestX-ray14 需自行向 NIH 申請授權，**不隨倉庫發布**。步驟與授權說明見
[`docs/dataset-sources.md`](dataset-sources.md)。下載後請讓目錄呈現：

```
<repo>/NIH-chest-xray/
├── Data_Entry_2017.csv
├── BBox_List_2017.csv          # 選用（bbox grounding 支線未進入主線）
├── train_val_list.txt
├── test_list.txt
└── images_001/ … images_012/   # 官方分卷的 1024×1024 PNG
```

路徑由 `src/config.py: DATA_ROOT = REPO_ROOT / "NIH-chest-xray"` 單點定義，
`eval_reproduce.py` 亦支援 `--data_root` 覆寫。**不要在程式碼中寫死本機絕對路徑。**

**English.** Point the repo-relative `NIH-chest-xray/` folder at your authorized copy, or
pass `--data_root`. No absolute local paths belong in the code.

### 3.1 先對數，再訓練 / Count the corpus before you train

官方分卷是 zip，而**截斷的 zip 不會報錯，它只會解到一半就停**：解壓結果是該卷檔名的連續
前綴，最後一個 case 往往只剩 `_000.png`，前面的 case 一個都不缺——所以看起來「檔案都在、
目錄很整齊」。我們在一次研究資產移轉中實測到 12 支卷裡有 11 支停在 4,010–4,070 張
（唯獨一支是滿的 10,000 張），總數 54,460／112,120，而訓練管線全程沒有一句抱怨，
只是默默用不到一半的影像去擬合標籤。

所以在建立快取之前，先把數量量起來：

```bash
find NIH-chest-xray -name '*.png' | wc -l                    # 期望 112120
for d in NIH-chest-xray/images_*/; do
  printf '%s %s\n' "$(basename "$d")" "$(find "$d" -name '*.png' | wc -l)"
done                                                          # 見下方期望值
```

期望值：`images_001` = 4,999、`images_002`–`images_011` 各 10,000、`images_012` = 7,121。
逐卷對不上時，重新取得該卷的**官方 zip 原件**並用 `unzip -t` 驗 CRC、比對檔案大小；
只重跑一次解壓是不會補回來的。索引側同樣要對：`src/data/labels.py: build_image_index()`
產出的長度必須是 112,120，否則 §6／§7 依賴的 77,988／8,536／25,596 三個 split 數字會跟著掉，
而 `docs/results.md` 的指標就失去可比性。

**English.** A truncated archive never fails loudly: you get a contiguous prefix of that
volume's entries — every case intact except the last, which is cut mid-series. In one asset
migration we measured 11 of 12 volumes stopped at 4,010–4,070 PNGs (one held the full
10,000), i.e. 54,460 of 112,120 images, while the training pipeline stayed silent and simply
fitted labels on less than half the corpus. Count before caching, and if a volume is short,
re-acquire the official zip and test it with `unzip -t` — re-extracting the same truncated
archive will not recover anything. `build_image_index()` must report 112,120 entries, or the
77,988／8,536／25,596 splits quoted throughout this file no longer describe what you trained on.

---

## 4. 取得權重 / Get the weights

訓練產物放在 Hugging Face，**不放 Git**（單一 `best.pt` 約 55 MiB，加上 `latest.pt` /
`emergency.pt` 與多組 run 會超過免費 LFS 配額）：

```bash
pip install -U "huggingface_hub[cli]"
hf download LawrenceBai/radlora-chestxray14 best.pt \
  --local-dir cache/ckpt/r16_all_aug_g37
```

驗證完整性（作者記錄值，取自原權重清單 `models/MANIFEST.json`）：

```bash
# size 58,132,801 bytes
sha256sum cache/ckpt/r16_all_aug_g37/best.pt
# 83f6e301b15b76c35946fa471b6a2c5908a1fd456994330a7cf8c1650f4a5f14
# 或（倉內工具，免 shell）
python -c "import sys; sys.path.insert(0,'src'); from utils.checkpoint_hash import *; print('see src/utils/checkpoint_hash.py')"
```

若 HF 倉尚未上線或你想要完全不同的起點，直接跳至 §6 自行訓練（需 §3 的資料與 §5 的快取）。

基礎模型 `microsoft/rad-dino` 採三級 fallback 自動取得：環境變數
`CXR_RAD_DINO_LOCAL` → 本機 `cache/models/rad-dino/` → Hugging Face 下載。離線環境可先手動下載：

```bash
hf download microsoft/rad-dino --local-dir cache/models/rad-dino
```

Rad-DINO 在 Hugging Face Hub 隨倉附 MIT `LICENSE`（2026-12-01 查證），但 Microsoft 的 Azure ML
模型目次標示為僅研究用途；本倉採較嚴立場，重現與後續使用請一律限定研究用途。

**English.** Weights ship via the Hugging Face model repo, not Git. Checksums are recorded
so you can verify what you downloaded; the base Rad-DINO weights are fetched automatically
(env var → local cache → Hub). Their Hub `LICENSE` file is MIT while Microsoft's Azure ML
catalogue calls the same weights research-only — this repo takes the stricter reading and
treats the whole pipeline as research use only.

---

## 5. 建立訓練快取 / Build the offline cache

```bash
python scripts/data/preprocess_lora_cache.py     # 518² uint8 PNG，約 21 GB
# 產物：cache/lora_imgs/{train,val,test}/，摘要寫入 cache/lora_imgs/manifest.json
```

這一步是**必要**的（`train_lora.py` 找不到快取會明確報錯），除非你以 `--no-cache`
走即時載圖（較慢，且 §4 的吞吐數字不再適用）。其他可選快取：

```bash
python scripts/data/extract_features.py           # frozen CLS 768-d embeddings
python scripts/data/extract_patches.py            # frozen patch-token 快取（probe 用）
```

**English.** Required for the production training path; optional embeddings only feed the
frozen-probe baselines in `docs/results.md` §4 rows 0–2.

---

## 6. 訓練 / Train

```bash
# 煙霧測試（建議先跑：~100 張/分割，含跨進程 resume 驗證）
python scripts/train/train_lora.py --limit 100 --epochs 2 --target all --augment

# 生產配置（重建 0.8462）
python scripts/train/train_lora.py --target all --augment \
  --schedule cosine --grid 37 --tag r16_all_aug_g37

# 崩潰後續跑（讀 cache/ckpt/<tag>/latest.pt）
python scripts/train/train_lora.py --target all --augment --tag r16_all_aug_g37 --resume
```

預設值（argparse，見 `scripts/train/train_lora.py`）：bs 16、epochs 5、lr 1e-4、
wd 1e-4、lora_r 16、alpha 16、head attnpool、grid **37**、schedule cosine、
warmup 0.05、grad-ckpt off、compile off、augment off、seed 42。
**因此重建 SOTA 只需補 `--target all --augment` 兩個旗標。**

產出：

- `cache/ckpt/<tag>/{best,latest,emergency}.pt` + `history.json`
- `cache/results/lora_<tag>.json`（含 `config`、`backbone_trainable_params`、
  `val_mean_auc`、`best_epoch`、`history[]`、`test_mean_auc`、`per_class_auc`）

實測參考：單 run 5,290 s（≈88 分鐘）、peak VRAM 6.77 GB、val 0.8748 @ ep3、
test 0.8462。注意 `--tag` 若未指定，會採 `r{r}_{target}_{schedule}_{head}_g{grid}`
自動命名，與本文使用的 `r16_all_aug_g37` 不同字串，評估時請用 `--tag` 對齊。

**English.** Only `--target all --augment` are needed on top of defaults; runtime, memory
and expected metric are stated so you can tell a slow machine from a wrong configuration.

---

## 7. 評估 / Evaluate

```bash
python scripts/eval/eval_reproduce.py --limit 64              # 煙霧
python scripts/eval/eval_reproduce.py                          # 全量 25,596，~206 s
python scripts/eval/eval_reproduce.py --tag r16_all_aug_g37 --out cache/results/
```

產出 `cache/results/eval_reproduce.json`（§2 的指標來源）、`eval_reproduce.npz`
（per-image 機率／標籤／檔名，**具隱私與授權疑慮，勿提交**）與
`cache/figs/{train_curve,per_class_auc_bar,roc_curves,pr_curves,prf_bar}.png`。
腳本內 `GRID = 37`、`DEFAULT_TAG = "r16_all_aug_g37"`、`RAD_DINO_LORA_BEST = 0.8462`，
因此重現與宣稱值會直接列在 console 摘要的 Δ 中。

其他評估入口：

```bash
python scripts/eval/validate_features.py            # 分割規模 + linear probe + 幾何診斷
python scripts/eval/probe_mlp.py                    # 基線 0.7950 / 0.8024
python scripts/eval/probe_attnpool.py               # 凍結 + attention pool 0.8295
python scripts/eval/nlp_ceiling_verify.py           # 標籤噪音分析（需先有 eval_reproduce.npz）
python scripts/eval/eval_supplementary.py           # 延伸統計（同上）
CXR_PACK_DIR=/path/to/pack python scripts/eval/eval_external.py   # 外部重抽包分層
```

**English.** Reproduction prints Δ against 0.8462 by construction; the npz it also writes
contains per-image labels and filenames and must stay out of version control.

---

## 8. 單張推論 / Single-image inference

```bash
python infer.py --check-deps                       # 只驗模型能否載入
python infer.py --image /path/to/your_cxr.png      # 自備影像
```

`infer.py` 的 `IMAGE_PATH` 預設指向 `samples/`，該目錄**不在倉內**（示範圖屬 NIH 受管控
影像），因此請務必用 `--image` 指定自己的檔案。輸出為 14 類機率、Youden 二值判定與
findings 清單；閾值從 `cache/results/eval_reproduce.json` 載入，因此 §7 需先跑過。

**English.** The default sample image is intentionally absent; always pass `--image`.
Binary decisions reuse the Youden thresholds written by `eval_reproduce.py`.

---

## 9. 推論 WebAPP / Run the demo

```bash
cd inference
pip install -r requirements_webapp.txt
# 推論核心位置解析：CXR_MODEL_PACK → 同階 nih-cxr-model-pack → 倉庫根
#   因此在本倉佈局下無需設定即可直接運作
export CXR_RAD_DINO_LOCAL=../cache/models/rad-dino      # 離線環境建議先備好
python webapp/app.py                                      # http://localhost:8080
python webapp/app.py --production                         # 僅印出 gunicorn 部署提示
```

前置條件：**本機 Ollama 服務**（預設 `http://localhost:11434`）與一個具 vision 能力的
本地模型。模型標籤以你的環境為準：

```bash
ollama pull <your-vision-model>
export OLLAMA_MODEL=<your-vision-model>
export OLLAMA_URL=http://localhost:11434
```

程式內 `OLLAMA_MODEL` 的預設字串是**作者環境的模型標籤**，不代表該標籤在任何機器上可解析；
`inference/README.md` 與本檔都以環境變數為準。啟動後 App 會背景暖啟模型
（`WARMUP_ON_START = True`，假輸入 1 次，30 秒逾時不擋啟動）。上傳限制：
≤16 MB、PNG/JPG/JPEG、每 IP 5 req/min（`config_webapp.py`、`app.py`）。

已知缺口（公開版尚未收斂的部分，誠實列出）：

1. WebAPP 的模型權重需放在**倉庫根**的 `cache/ckpt/r16_all_aug_g37/best.pt`
   （經 `CXR_MODEL_PACK`／倉庫根解析），與 §4 指令一致；若你把權重放在其他位置，需設
   `CXR_MODEL_PACK`。
2. 展示側的診斷書為**模擬文件**（醫師／醫院欄空白佔位），並非任何醫療證明。
3. 未提供公開示範（HF Space）：推論硬性要求 CUDA，免費 CPU Space 無法承載，
   因此以靜態流程說明 + 可複製指令取代。
4. **`--production` 不會真的換伺服器**：它只印出 gunicorn 提示並繼續用 Flask dev server；
   安全標頭由 `app.py: _set_security_headers()` 自行設定（CSP、`X-Frame-Options` 等），
   `flask-talisman` 列在依賴中但主應用程式未使用。另注意該提示字串建議的
   `socketio.GeventSocketIOWorker` 與本應用的 `async_mode="threading"` 不一致——
   若要真的用 gunicorn，應改用 `--worker-class gthread --threads N`，否則 Socket.IO
   進度推送不會動作（此處只印字串、不會執行，故不影響本倉測試）。
5. `install_local.sh` / `install_local.bat` 原本以 editable install 指向舊研究佈局的訓練側
   目錄（本倉無該路徑且根目錄無 packaging 檔，會直接失敗），現已改為安裝
   `requirements_webapp.txt` 並檢查推論核心是否可解析。展示側不需要額外安裝訓練側套件：
   `inference_bridge.py` 會把倉庫根與 `src/` 加進 `sys.path`。

**English.** The demo needs a local Ollama with a vision-capable model; the default model tag
is the author's environment string and is overridable. No public Space is offered because
inference hard-requires CUDA. The certificate is a simulated document with blank
practitioner fields.

---

## 10. 測試與 CI / Tests and CI

```bash
# 訓練側（torch-free）
pytest                                 # 預期 9 passed

# 推論側
cd inference/webapp && pytest          # 預期 33 passed（橋接測試依條件跳過）

# 全樹語法檢查
python -m compileall -q .              # 預期 exit 0

# 繁體字形閘門（本倉文件與腳本一律繁體）
python tools/zh_variant_scan.py        # 預期 [OK] 未發現簡體字形；有命中即 exit 1
```

`inference/webapp/tests/conftest.py` 在「環境無 torch」或「找不到任何 .pt/.pth」時，
以 `collect_ignore_glob` 跳過 `test_inference_bridge.py`（2 項測試），
所以**公開發布樹（不含資料與權重）測到的 33 passed 不含橋接測試**；
在同時具備 torch 與權重的研究環境中，橋接測試才會實際執行。CI 的兩個 job 分別對應：

| Job | 內容 | 依賴 |
| --- | --- | --- |
| `core` | `compileall` + 倉庫根 `pytest` + `tools/zh_variant_scan.py` | 僅 pytest（不裝 torch） |
| `inference` | `inference/webapp` 的 `pytest` | torch CPU wheel + numpy/pillow/requests |

**English.** The public tree carries no weights, so two bridge tests are skipped by
conftest rather than failed; the `inference` CI job installs a CPU torch wheel, and the
bridge tests only actually execute where torch *and* a checkpoint are both present.

---

## 11. Docker / Containers

```bash
# 訓練側（CUDA 12.8 + Python 3.12 基底映像）
docker build -t nih-cxr .
docker run --gpus all -v "$PWD/cache:/app/cache" nih-cxr

# 推論展示側
cd inference
docker build -t nih-cxr-webapp .
docker run --gpus all -p 8080:8080 -v "$PWD/../cache:/app/cache" nih-cxr-webapp
```

映像**不含**資料集與權重（`.dockerignore` 已排除 `cache/`），需在執行時掛載或於容器內下載。

**English.** Images carry code only; mount your authorized data and weights at runtime.

---

## 12. 常見失敗 / Troubleshooting

| 症狀 | 原因 | 處置 |
| --- | --- | --- |
| `LoRA cache missing/empty at ...` | 未跑 §5 | 執行 `scripts/data/preprocess_lora_cache.py`，或改用 `--no-cache` |
| `ERROR: checkpoint not found: ...best.pt` | 未下載權重或 `--tag` 不符 | 依 §4 下載；確認 `--tag` 與目錄名一致 |
| 訓練在長跑中拋 CUDA `RuntimeError` | sm_120 + torch 2.11 長跑穩定性（根因未 100 % 確認） | 腳本會寫 `emergency.pt`；用 `--resume` 續跑，並避免開啟 grad-ckpt |
| `accessing tensor output of CUDAGraphs ...` | `torch.compile` 用了 CUDA Graphs 模式 | 保持 `--compile` 關閉，或僅用 `mode="default"`（`src/config.py`） |
| bs≥48 時吞吐崩到個位數 img/s | allocator thrashing | 回到 bs=16，用 `--grad_accum` 放大有效 batch |
| 裝了 xformers 後 torch 被降版 | sm_120 不相容套件強制改依賴 | 移除 xformers；注意力用原生 SDPA |
| WebAPP 推論按鈕無回應 | Ollama 未啟動或模型無 vision 能力 | 檢查 `OLLAMA_URL`、`ollama list`；斷路器會在 UI 顯示降級狀態 |
| 評估結果比 0.8462 低千分位級別 | bf16 抖動、cuDNN autotune 差異、非同一 GPU | 以 Δ 判斷（`eval_reproduce.py` 會印出），勿把 ±0.0002 當成退步 |

**English.** Every row above was hit during the original research or engineering pass; the
crash-recovery mechanism (`emergency.pt` + `--resume`) exists precisely because of the
sm_120 long-run instability.
