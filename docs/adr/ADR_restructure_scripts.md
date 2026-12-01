# ADR: scripts/ 子目錄化與廢棄 lineage 歸檔 / Script grouping

- **Date**: 2026-07-02（公開版重寫：2026-12-01）
- **Status**: Accepted（已執行，並通過逐腳本 `py_compile` 與 CLI 煙霧驗證）
- **Related**: `ADR_restructure_2026-07-01.md`、`docs/blueprints/active/blueprint_restructure_scripts.mmd`

## Context

研究過程中 scripts/ 以時間編號命名（`02_`、`07_`、`16_`…），到結案時出現四個問題：

1. **編號衝突**：兩個不同的實驗共用 `16_` 前綴。
2. **編號不語意**：序號反映的是「何時寫的」而非「做什麼」，凍結探针、訓練、評估與廢棄實驗
   混在同一序列裡。
3. **廢棄方向散在主目錄**：DINOv3、from-scratch、cleanlab、teacher 校正等已證明無效或
   已飽和的腳本與主線並列，接手者無法辨識主線。
4. **docs/ 無 active / archive 之分**。

**English.** Time-based script numbering had become ambiguous: two experiments shared the
same prefix, numbers encoded chronology rather than function, and four demonstrated-dead
branches sat next to the production path.

## Blast Radius 查證

重排前先做依賴面確認（皆為可重複檢查的事實，而非假設）：

- 所有腳本皆以 `REPO = Path(__file__).resolve().parent.parent` 取得倉庫根 → 進入子目錄後需
  改為 `parents[2]`。
- 腳本之間**沒有互相 import**（每支都是獨立入口，只 import `src/`）→ 子目錄化不會破壞
  跨腳本依賴。
- 根目錄的 `infer.py` 用 `parent`，不受影響。
- 打包腳本以 glob 收集 scripts → 需改成遞迴 glob（`scripts/**/*.py`）。
- `docs/adr/` 內的舊檔名引用屬**歷史紀錄**，保留當時名稱，並在每份 ADR 頂部加註
  「現行路徑以 `docs/architecture.md` 為準」。

## Decision

### scripts/ 結構（現況）

```
scripts/
├── 00_install.(sh|bat)      依賴安裝（依 OS 選 cu128 index）
├── data/                    preprocess_lora_cache · extract_features · extract_patches
├── train/                   train_lora（主線）
├── eval/                    validate_features · probe_mlp · probe_attnpool ·
│                            eval_reproduce · eval_external · eval_supplementary ·
│                            nlp_ceiling_verify
├── tools/                   profile_vram · npu_benchmark
├── deliver/                 archive · package_final（本機成果打包）
└── publish_to_inference.py  訓練側 → 展示側的同步輔助
```

### 未隨公開版發布的支線

以下實驗的產生腳本屬**已歸檔的廢棄 lineage**，公開版不含其程式碼；對應數值仍記錄在
`docs/results.md` §6，並註明「腳本未隨倉發布」：

- DINOv3 特徵抽取與 probe（骨幹消融，負結果 0.7923）
- from-scratch 前處理快取支線（CLAHE + z-score 路徑）
- confident-learning 標籤診斷（診斷用，未用於過濾重訓）
- teacher soft-label 產生腳本（兩跑皆未超越基線）

`docs/blueprints/active/` 只保留仍對應現行程式碼的藍圖；純工作目錄整理類的舊藍圖在公開版
改為描述「產物分層」本身（見 `blueprint_restructure.mmd`）。

**English.** Four dead-branch generating scripts stay archived (their measured numbers are
still reported, flagged as such), and only blueprints that map to shipped code are published.

## Tradeoffs

- ✅ 主線（`train/train_lora.py` → `eval/eval_reproduce.py`）一眼可辨。
- ✅ 廢棄方向與工具腳本分離，降低誤用風險。
- ✅ 因為腳本彼此不 import，子目錄化的實際風險遠低於表面。
- ⚠️ 需機械式修改十餘支腳本的根目錄運算，並逐支 `py_compile` 驗證。
- ⚠️ 文件與 ADR 的舊檔名引用變成歷史名稱（以頂部註解處理，不做全量改寫，避免抹去脈絡）。

## Verification

- 全部腳本與 `src/` 通過 `py_compile`（公開版另跑 `python -m compileall -q .` → exit 0）。
- `pytest`（倉庫根）7 passed、`cd inference/webapp && pytest` 33 passed。
- `scripts/deliver/*` 仍只在具備 `cache/` 的研究環境可用（公開版刻意保留此限制並說明）。
