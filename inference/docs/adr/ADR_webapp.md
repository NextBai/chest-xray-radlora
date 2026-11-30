# ADR: 推論展示側架構決策 / Inference demo architecture

- **Date**: 2026-07-27（最後更新：2026-12-01，依現行程式碼重寫）
- **Status**: Accepted
- **Scope**: `inference/webapp/`

> 本 ADR 記錄展示側的架構決定與取捨。先前版本曾記錄「雲端 Gemini 服務」階段的設計與
> 憑證處理討論；該分支已在 2026-07-02 整段移除（見決策 2），本檔不再重複其內容，
> 也**不曾**包含任何金鑰值。

**English.** This ADR records the demo-side decisions as implemented today. An earlier
revision documented a cloud-LLM branch and its credential handling; that branch was removed
on 2026-07-02 (Decision 2) and is not restated here. No key value was ever stored in this
file.

---

## Context

訓練側已完成 `r16_all_aug_g37`（test 25,596 macro AUROC 0.8462，來源
`cache/results/eval_reproduce.json`）與單張 CLI 入口 `infer.py`。展示需求是：讓研究者
在**自己的機器**上上傳一張胸部 X 光，看到 14 類機率與一份可列印的報告樣本，過程中
不把影像送到任何雲端服務。

**English.** The training side had a checkpoint and a CLI. The demo requirement was local:
upload one image on your own machine, see 14 probabilities plus a printable report sample,
with no image ever leaving the box.

## Options / Decisions

### 決策 1：Web 框架與進度推送

| 方案 | 額外依賴 | 與 torch CUDA 共存 | 並發 |
| --- | --- | --- | --- |
| Flask + SocketIO（`async_mode="threading"`） | 無 | 佳 | 研究用足夠 |
| Flask + SocketIO（eventlet / gevent） | eventlet 或 gevent | 有 monkey-patch 衝突風險 | 高 |
| 純同步 HTTP（無即時進度） | 無 | 最佳 | 低 |

**Decision**: 第一項。`app.py` 以 `SocketIO(app, cors_allowed_origins="*",
async_mode="threading")` 啟動。取捨見「負面」節：threading 模式下背景執行緒的定點投遞
`emit(to=sid)` 投不到客戶端（實測：進度執行但前端收不到），因此改為**廣播**。

### 決策 2：報告生成採純本地 Ollama

| 方案 | 隱私 | 憑證需求 | 品質可控性 |
| --- | --- | --- | --- |
| 純本地 Ollama（多模態） | 影像不出機 | 無 | 取決於本機模型 |
| 雲端生成式 API | 影像上傳至第三方 | 需 API key | 穩定但需金鑰管理 |
| 僅模板、無自由文字 | 影像不出機 | 無 | 無語言變化性 |

**Decision**: 純本地 Ollama，雲端分支與殘留金鑰讀取邏輯**整段移除**
（`llm_service.py` 只打 `POST {OLLAMA_URL}/api/chat`，`config_webapp.py` 內無任何金鑰欄位）。
理由：展示訴求是隱私友善的本機管線，且避免把憑證管理問題帶進公開倉。
代價：輸出品質與可用模型綁在使用者本機環境，`OLLAMA_MODEL` 預設值是作者環境的模型標籤，
必須由使用者覆寫。

### 決策 3：模型載入方式

**Decision**: `inference_bridge.py` 直接 import 倉庫根的 `infer.py`，以模組級單例
lazy-load（雙重檢查鎖）+ 啟動時背景暖啟（`WARMUP_ON_START = True`，假輸入
`(1,3,518,518)`，30 秒逾時不擋啟動）。推論核心根目錄由 `config_webapp.py:
_resolve_repo_root()` 解析：`CXR_MODEL_PACK` → 同階 `nih-cxr-model-pack/` → 倉庫根，
判定基準是該目錄存在 `infer.py`。

理由：訓練側與展示側必須共用同一條前處理與模型組裝路徑（bit-exact），否則展示的機率
與評估報告不是同一件事；同時把「本機絕對路徑」從程式裡徹底移除。

### 決策 4：診斷書採擬真模板 + 空白佔位

**Decision**: `diagnosis_template.py` 依台灣診斷證明書慣例排版，但 `HOSPITAL` 與
`PHYSICIAN` 全部欄位為**空字串**，前端以底線佔位顯示「待填」，並恆久顯示研究用途標示。
`static/svg/stamp.svg` 僅作版面示意。

理由與界線：報告樣本需要 realistic 的版面才有驗證價值，但擬真醫療文書本身有被濫用的風險，
因此採用「結構擬真、身分資訊刻意缺席」的做法，讓產物無法被當成證明文件使用。
**任何情況下不得偽造醫療機構或醫師資訊。**

### 決策 5：上傳防護

**Decision**: `MAX_CONTENT_LENGTH = 16 MB`、副白名單 `png/jpg/jpeg`、每 IP 5 req/min
記憶體令牌桶（`app.py: _check_rate_limit`）、`_set_security_headers()` 下 CSP /
`X-Frame-Options: DENY` / `nosniff` 等標頭。`flask-talisman` 在依賴清單中但主應用程式
採自有標頭邏輯，`--production` 旗標目前只印出 gunicorn 部署提示，仍走 Flask dev server。

## Consequences

### 正面

- 訓練側推論邏輯零修改重用（單一真源），展示機率與評估報告可互相對照。
- 模型常駐，避免每次請求重載 86M 骨架 + adapter + head。
- 全離線：無雲端金鑰、無影像外送、斷網可跑（前提是本機已有 Rad-DINO 與 checkpoint）。
- 擬真版面但無身分資訊，兼顧展示價值與濫用防護。

### 負面 / 待觀察

- **廣播進度事件**：多視窗會互相收到對方任務的進度，單人研究使用可接受；多人使用需改
  eventlet/gevent 恢復定點投遞，但那與 torch CUDA 的 monkey-patch 相容性未評估。
- **暖啟需 GPU**：`WARMUP_DEVICE = "cuda"`，無 CUDA 環境下首請求才會發現失敗並降級為
  lazy-load 報錯；`--check-deps` 只給警告。
- **文字生成品質依賴本機模型**：語言守衛（`llm_service.py`）能擋重複迴圈與非繁體中文輸出，
  但無法保證醫學敘述正確性 → 這是展示側不進臨床使用的核心理由之一。
- **測試涵蓋為邏輯級**：斷路器狀態機、模板渲染、語言守衛各有測試，但端到端（含真實推論）
  只有在同時具備 torch 與權重時才會執行（見 `tests/conftest.py`）。

## References

- 現行實作：`inference/webapp/{app,config_webapp,inference_bridge,llm_service,
  ollama_resilience,ollama_status,diagnosis_template,lesion_atlas}.py`
- 設計藍圖：`inference/docs/blueprints/blueprint_webapp.mmd`
- 測試：`inference/webapp/tests/`
- 資料與權重授權：`docs/dataset-sources.md`
