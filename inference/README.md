# NIH CXR 推論展示 WebAPP / Inference Demo

> **僅研究用途、非醫療器材、不得用於診斷。** 本展示把凍結 Rad-DINO + LoRA 的分類結果
> 與本地 Ollama 多模態模型組合成一份**模擬**診斷書（醫院／醫師欄位刻意空白），
> 用來探討「模型輸出 → 報告文字」的工作流，不構成任何醫療建議。
>
> **Research use only — not a medical device, must not be used for diagnosis.**
> The certificate is a simulated document with blank practitioner fields.

訓練側完整說明見 [`../README.md`](../README.md) / [`../README.en.md`](../README.en.md)，
架構決策見 [`docs/adr/ADR_webapp.md`](docs/adr/ADR_webapp.md)。

---

## 1. 前置需求 / Prerequisites

| 項目 | 需求 |
|---|---|
| Python | 3.12（CI 以 3.12 驗證） |
| GPU | 需要 CUDA GPU。`infer.py` 的裝置為 `"cuda"`，**無 CPU fallback**，因此無法跑在純 CPU 的免費 Space 上 |
| 分類權重 | 倉庫根的 `cache/ckpt/r16_all_aug_g37/best.pt`（取得方式見 [`../docs/reproduction.md` §4](../docs/reproduction.md)） |
| Rad-DINO 骨幹 | 首次建立模型需可載入 `microsoft/rad-dino`（Microsoft Research License，須自行於 HF 接受條款）。可用 `CXR_RAD_DINO_LOCAL` 指向本機目錄以離線執行 |
| LLM 後端 | 本地 [Ollama](https://ollama.com)，需具備視覺能力的模型。`config_webapp.py` 的預設標籤是作者環境字串，請用 `OLLAMA_MODEL` 覆核 |
| 測試 | **免 GPU、免權重**：`webapp/tests/` 的純邏輯測試可在任何機器執行 |

**English.** CUDA is mandatory for the demo itself (no CPU path), the classifier checkpoint
lives at the repository root, and a vision-capable local Ollama model supplies the report
text. The test suite runs without GPU or weights.

---

## 2. 安裝 / Install

```bash
cd inference
bash install_local.sh        # Windows: install_local.bat
```

腳本只做兩件事：安裝 `requirements_webapp.txt`，然後印出「推論核心根目錄是否解析成功」。
**不需要**把訓練側以 editable 方式安裝——`inference_bridge.py` 會把倉庫根與 `src/`
加進 `sys.path`，維持單一真源、避免推論程式碼被複製成第二份。

---

## 3. 執行 / Run

```bash
cd inference/webapp
python app.py                # http://localhost:8080
```

啟動後會背景暖啟模型（`WARMUP_ON_START = True`，假輸入 1 次、30 秒逾時且不阻擋啟動），
並每 15 秒 ping 一次 Ollama 健康狀態。

`--production` **只做提示、不換伺服器**：它印出 gunicorn 建議字串後仍以 Flask dev server
執行（該字串建議的 gevent worker 與本應用的 `async_mode="threading"` 不一致，若真要跑
gunicorn 請改用 `--worker-class gthread`）。安全標頭由 `app.py` 的
`_set_security_headers()` 手動設定（CSP、`X-Frame-Options` 等）；`flask-talisman` 雖列在
依賴中但未被使用。

---

## 4. 環境變數 / Environment variables

| 變數 | 預設 | 說明 |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API 端點 |
| `OLLAMA_MODEL` | `gemma4:26b-a4b-it-qat` | 作者環境的模型標籤，**換機器請覆核** |
| `CXR_MODEL_PACK` | （自動解析） | 推論核心根目錄。優先序：本變數 → 同層 `nih-cxr-model-pack` → 倉庫根（判準是該目錄存在 `infer.py`） |
| `CXR_RAD_DINO_LOCAL` | （未設定） | Rad-DINO 權重的本機目錄，離線環境用 |

本倉的標準佈局下 `CXR_MODEL_PACK` **不必設定**：`inference/webapp/` 的兩層父目錄就是倉庫根。

---

## 5. 目錄 / Layout

```
inference/
├── requirements_webapp.txt  展示側依賴
├── Dockerfile               展示側映像；推論仍需 GPU
├── install_local.sh|.bat    安裝輔助（見 §2）
├── docs/
│   ├── adr/ADR_webapp.md    五項展示側設計決策
│   └── blueprints/blueprint_webapp.mmd
└── webapp/
    ├── app.py               Flask + SocketIO(threading) 主程式、上傳與限流、安全標頭
    ├── config_webapp.py     所有常數的單一真源（含 REPO 解析）
    ├── inference_bridge.py  模型延遲載入單例，沿用倉庫根 infer.py
    ├── llm_service.py       Ollama /api/chat（圖文併入、JSON schema、語言守衛）
    ├── ollama_resilience.py 斷路器 + 重試
    ├── ollama_status.py     背景健康檢查
    ├── diagnosis_template.py 模擬診斷書（醫師／醫院欄空白）
    ├── lesion_atlas.py      14 類典型位置知識庫（供 LLM 定位先驗）
    ├── static/css/          tokens.css · base.css · components.css · print.css
    ├── static/js/app.js     前端進度與結果渲染
    ├── static/svg/          logo · stamp · ink-brush · folded-corner
    ├── templates/index.html
    └── tests/               免 GPU 的純邏輯測試 + conftest 條件跳過橋接測試
```

---

## 6. 測試 / Tests

```bash
cd inference/webapp
pytest                     # 預期 33 passed；橋接測試在缺少 torch／權重時自動跳過
```

`tests/conftest.py` 以「能否 import torch 且 `best.pt` 存在」決定是否收集
`test_inference_bridge.py`，因此在無 GPU 的一般開發機與 CI 上都能得到穩定結果。

---

## 7. 上傳限制 / Upload guardrails

- 檔案大小 ≤ **16 MB**（`MAX_CONTENT_BYTES`）
- 允許格式 **png / jpg / jpeg**（`ALLOWED_EXTENSIONS`）
- 每 IP **5 req/min**（`app.py: _check_rate_limit()`，超過回 503）
- 上傳目錄 `webapp/_uploads/` 採延遲建立，且已在 `.gitignore` 排除

---

## 8. Docker

```bash
cd inference
docker build -t chest-xray-radlora-webapp .
docker run --gpus all -p 8080:8080 \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  -v "$PWD/../cache:/app/cache" \
  chest-xray-radlora-webapp
```

容器仍需宿主 GPU 與可達的 Ollama；`Dockerfile` 只打包展示側程式碼與依賴，
**不含**任何權重或 NIH 影像。

---

## 9. 已知限制 / Known limits

1. 分類器的 0.8462 macro AUROC 是對 **NLP 自動標籤**的擬合度，且弱類（Infiltration、
   Pneumonia、Consolidation）落在 0.71–0.77；診斷書文字由 LLM 生成，可能與模型判定不一致。
2. 無身份驗證、無稽核日誌、Socket.IO 走 threading 的廣播模式——只適合本機研究展示。
3. 診斷書為模擬文件，**不得**作為任何醫療證明。
4. 未經放射科醫師盲評（僅研究用途）。

**English.** The headline metric measures fit to NLP-derived labels, the demo has no
authentication, and the printed certificate is a mock document. See
[`../docs/results.md`](../docs/results.md) and
[`../README.en.md` §8](../README.en.md) for the full limitation list.
