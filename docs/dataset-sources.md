# 資料來源與授權 / Dataset Sources & Licensing

結論先講：**本倉庫只含程式碼、測試與文件。原始影像、官方標籤檔與任何 per-image 衍生
產物一律不進 Git**，因為它們受 NIH 的取用條件約束，且體量遠超免費託管配額。
你需要自行取得授權後下載，再依 [`docs/reproduction.md`](reproduction.md) §3 擺放。

**English.** Bottom line first: this repository ships code, tests and docs only. Raw images,
the official label files and every per-image derivative stay out of Git because they are
bound by NIH's access terms and far exceed free hosting quotas. You download them yourself.

---

## 1. 主資料集：NIH ChestX-ray14

| 項目 | 內容 |
| --- | --- |
| 釋出者 | NIH Clinical Center（美國國立衛生研究院臨床中心） |
| 內容 | 112,120 張去識別化的正面胸部 X 光，1024×1024 8-bit 灰階 PNG，共 30,805 位病人 |
| 標籤 | 14 類異常的多標籤（`No Finding` 除外），由放射科報告經 **NLP 自動抽取** |
| 標籤檔 | `Data_Entry_2017.csv`（Image Index、Finding Labels、Patient ID、Age、Sex、View Position） |
| 分割檔 | 官方 `train_val_list.txt` / `test_list.txt`（**依檔名**，非依病人） |
| 輔助檔 | `BBox_List_2017.csv`（放射科醫師標記的病灶框，覆蓋率極低；本倉僅保留讀取路徑定義，主線未使用） |
| 官方入口 | NIH Chest X-ray14 專案頁與 NIH 下載通道；歷史連結 `nihcc.app.box.com/v/ChestXray-NIHCC` |
| 原始論文 | Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Diseases*, CVPR 2017（NIH14 為其擴充版） |

取用步驟：

1. 由 NIH 官方入口提出下載請求，閱讀並接受當時的取用／散布條款（ NIH 的影像與標註需經其
   指定通道取得，條款可能更新，**請以官方頁面為準**，不要沿用他人的下載）。
2. 下載 12 個影像分卷與 3 個 CSV／list 檔。
3. 解壓到倉庫根的 `NIH-chest-xray/`（見 `src/config.py: DATA_ROOT`），或於評估腳本用
   `--data_root` 指定。
4. **解壓完先對數**：12 支卷應為 4,999／10,000×10／7,121，合計 112,120。截斷的 zip 只會
   留下連續前綴而不報錯，數量不足請重新取得該卷原件並 `unzip -t` 驗 CRC，
   檢查指令與案例見 [`docs/reproduction.md`](reproduction.md) §3.1。

**English.** Request access through NIH's official channel and accept whatever terms are in
force at download time — they change, and a mirror's copy does not transfer your
obligations. Then unpack the 12 image archives plus `Data_Entry_2017.csv`,
`train_val_list.txt`, `test_list.txt` into `NIH-chest-xray/` at the repo root.

### 為何本倉不附資料

1. **授權**：影像與標註的再散布權限屬於 NIH 與 downloader 之間的條款，倉庫作者無權代為散布。
2. **體量**：影像 ~45 GB、訓練快取 ~21 GB。GitHub Free 不建議使用 LFS（10 GiB 儲存 +
   10 GiB 月流量、單檔 100 MB 上限），因此倉庫維持**純程式碼與文件**。
3. **可重建性**：所有衍生資料都有對應腳本（`scripts/data/*`、`scripts/eval/*`），
   持有授權者可完整重建，無需依賴本倉快照。

---

## 2. 標籤品質：這是文獻級缺陷，不是本專案的錯

NIH14 的標籤來自報告 NLP 抽取，未經放射科醫師逐例複核，因此存在系統性漏標與誤標。
本專案以 `scripts/eval/nlp_ceiling_verify.py` 量化其影響（訓練集噪音陽性率與 test AUROC
相關 **−0.697**，來源 `cache/results/nlp_ceiling_verify.json`），並在
`docs/results.md` §8 說明「天花板是標籤、不是模型」。`augment.py` 的註解亦記錄了
「Nature Medicine 2024 警告隨機增強會傷害公平性」這類文獻約束。

使用本倉訓練結果時，請一併轉述此限制：**0.8462 是「對 NLP 標籤的擬合度」，
不是「對疾病的存在與否的判別準確度」。**

**English.** NIH14 labels are NLP-extracted, not radiologist-adjudicated. The measured
correlation (−0.697) between per-class label noise and test AUROC means 0.8462 should be
read as agreement with NLP labels, not as diagnostic accuracy.

---

## 3. 模型權重的授權 / Model weights

| 來源 | 授權 | 本倉處理方式 |
| --- | --- | --- |
| `microsoft/rad-dino`（ViT-B/14，86M） | Hub 隨倉附 **MIT** `LICENSE`（2026-12-01 查證），但 Microsoft 的 Azure ML 模型目次把同一權重標示為僅研究用途 → 兩處不一致，本倉採較嚴立場：**僅研究用途** | 不入 Git；由 `src/models/backbone.py` 自動取得（env → 本機快取 → Hub） |
| 本專案 LoRA adapter + head checkpoint（`best.pt`，55 MiB） | 本倉程式碼採 MIT；衍生自 Rad-DINO，**本作者自願以僅研究用途發布** | 放 Hugging Face `LawrenceBai/radlora-chestxray14`，Git 只留載入程式碼與 SHA256 驗證指令 |
| `facebook/dinov3-vitl16-pretrain-lvd1689m`（消融支線） | Meta gated 模型，需本人同意條款才能下載 | 只保留程式碼與說明；該支線結果為負（`docs/results.md` §6），**他人無法照原樣重跑** |
| Ollama 本地 VLM（展示側） | 依各模型自身的授權 | 倉內不含模型，僅含呼叫程式；預設模型標籤是作者環境名稱 |

**English.** The upstream licence statement is inconsistent: `microsoft/rad-dino` ships an MIT
`LICENSE` on the Hugging Face Hub (verified 2026-12-01), while Microsoft's Azure ML catalogue
describes the same weights as research-only. Rather than pick the looser reading, this project
publishes the derived adapters for **research use only** as the author's own condition, so MIT
over the repo's code still does not imply commercial use of the weights. DINOv3 is gated and its
ablation cannot be re-run by third parties. The demo LLM is never bundled.

---

## 4. 刻意排除的衍生產物 / Excluded derivatives and why

下表是原研究環境中存在、但**刻意不進公開版**的檔案類別（`.gitignore` 已用
`*.pt *.pth *.ckpt *.onnx *.safetensors *.bin *.npz *.pkl` 與
`/cache/ /data/ /results/ /samples/` 等規則擋下）：

| 產物 | 內容 | 排除原因 | 如何重建 |
| --- | --- | --- | --- |
| `cache/results/eval_reproduce.npz` | test 集 25,596 筆 per-image 機率、標籤與檔名 | NIH 受管控資料衍生 + 可還原個別影像身分 | `python scripts/eval/eval_reproduce.py` |
| `cache/results/eval_reproduce.json` 等 `*.json` | 評估彙總（本檔引用的就是這些數值） | 內嵌本機絕對路徑與受管控衍生欄位（如外部包評估的 `pack_dir`） | 同上；數值已由 `docs/results.md` 轉錄 |
| `cache/results/soft_targets_train.npy` | 77,988 筆訓練 soft 標籤 | 直接由受管控標籤衍生 | teacher 實驗腳本（已歸檔，未隨倉發布） |
| `cache/index/image_index.pkl` | 112,120 檔名 → 本機路徑索引（~13 MB） | 洩漏本機目錄結構、屬資料集衍生 | `src/data/labels.py: build_image_index()` |
| `cache/ckpt/**/*.pt` | 各實驗 checkpoint（單檔 55–56 MiB） | 超過 GitHub 警告門檻、授權受限 | HF 下載或自行訓練 |
| `cache/lora_imgs/`、`cache/features/` | 518² 影像快取（~21 GB）、patch embeddings（~24 GB） | 體量與授權 | `scripts/data/preprocess_lora_cache.py`、`scripts/data/extract_*.py` |
| `cache/figs/*.png` | 論文級圖表 | 由 per-image 資料產生、屬衍生 | `eval_reproduce.py` 第 6 步自動重繪 |
| `samples/*.png` | 過去作為 CLI 預設值的示範影像 | **屬 NIH 真實影像（其檔名即影像 ID）**，不得再散布 | 自備影像 + `infer.py --image` |
| 未發表稿件與送審流程文件 | 論文草稿、投稿與 endorsement 流程紀錄 | 尚未公開發表 | 不適用（請等正式發表） |
| 內部交接與工作區操作紀錄 | handover、session anchor、第三方工作區 ID、含本機帳號路徑的計畫檔 | 第三人 PII 與私人工作區資訊、對公眾無價值 | 不適用（已移除） |

**English.** Every excluded class is either (a) a controlled-data derivative, (b) a machine
layout leak, (c) too large for free hosting, or (d) private working material. Each row
names the shipped script that regenerates it.

---

## 5. 本倉自身的路徑與隱私設計

`src/config.py` 與 `inference/webapp/config_webapp.py` 一律以
`Path(__file__).resolve().parent…` 派生路徑；推論核心的位置由環境變數 `CXR_MODEL_PACK`
或相對候選解析（`config_webapp.py: _resolve_repo_root()`），因此**公開版不含任何本機絕對
路徑與帳號**。評估的外部測試包位置改用 `CXR_PACK_DIR`／`--pack_dir` 提供
（`scripts/eval/eval_external.py`）。憑證與金鑰類檔案由 `.gitignore` 排除，展示側為純本機
Ollama、**不需要任何 API key**。

**English.** All paths are derived relative to the file or supplied by environment
(`CXR_MODEL_PACK`, `CXR_PACK_DIR`, `CXR_RAD_DINO_LOCAL`); the demo runs fully local with no
API key, and secrets are git-ignored.

---

## 6. 免責聲明 / Disclaimer

本倉與相關產物（包含推論展示中 render 出的診斷書樣式）**僅供學術研究與方法驗證**，
**不是醫療器材**，未經過任何監管單位的審查或核可，**不得用於臨床診斷、治療決策或健康篩檢**。
任何使用者自行承擔使用風險；程式輸出的數值不應被解讀為醫療建議。

**English.** Research use only. Not a medical device; not cleared or approved by any
regulatory authority; must not be used for clinical diagnosis, treatment decisions or
screening. Simulated certificates produced by the demo carry no medical validity.
