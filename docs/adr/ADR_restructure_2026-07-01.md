# ADR: 研究產物與文件目錄重排 / Artifact & docs layout

- **Date**: 2026-07-01（公開版重寫：2026-12-01）
- **Status**: Accepted
- **Related**: `src/config.py`（路徑常數）、`.gitignore`

## Context

純研究階段結束後，工作目錄出現兩類問題：

1. `cache/` 根目錄堆了數十個扁平檔案（結果 JSON、訓練 log、圖表、npy/npz/pkl 中間檔與
   兩個 checkpoint 子目錄），難以判斷哪個產物對應哪個實驗。
2. `docs/` 下的決策紀錄與設計藍圖混在同一層，且路徑引用散落各腳本。

約束：重排**不得**破壞「以 `best.pt` 重現 0.8462」與「以原始 PNG 單張推論」兩條能力。

**English.** After the research phase the artifact directory was a flat pile of result
JSONs, logs, figures, arrays and checkpoint folders, and path references were scattered
across scripts. Any reorganisation had to preserve two capabilities: reproducing 0.8462 from
`best.pt`, and single-image inference from raw PNGs.

## Options

| 方案 | 改動 | 對重現的風險 |
| --- | --- | --- |
| A 輕量 | 僅刪過時檔 + docs 分子目錄 | 零 |
| **B 深度** | cache 分 4 子目錄 + 路徑常數集中 + 全部腳本改寫 | 高（需逐腳本驗證） |
| C 最保守 | 只刪無用檔 | 零 |

## Decision

**方案 B**，理由與控管方式：

- **路徑單點定義**：`src/config.py` 新增 `CKPT_DIR / RESULTS_DIR / FIGS_DIR / INDEX_DIR`
  與可重建的大型快取常數（`FEATURES_DIR`、`LORA_CACHE_DIR`、`SCRATCH_DIR`、
  `DINOV3_CACHE_DIR`），腳本一律引用常數，禁止 `CACHE_DIR / "xxx.json"` 形式的硬編碼。
  這是現況（`src/config.py:26-38`）。
- **可重建與否分離**：能被腳本重新產生的大型中間產物（embeddings、518² 影像快取）列為
  「按需重建」，不進入版本控制，也不進入公開版。
- **驗證閘口**：重排後逐腳本 `py_compile`，並實際走一次「載入 `best.pt` → 前處理 → 取得
  `(3,518,518)` 張量」與「快取缺失時 fallback 到原始 PNG」的路徑，確認能力未斷。

## Consequences

- 產物語意分明：`cache/ckpt/<tag>/`、`cache/results/`、`cache/figs/`、`cache/index/`。
- 移除過時 log 與已被取代的結果 JSON。
- 代價：改動面大（十餘支腳本 + config + 忽略檔規則 + 文件引用），且必須重新跑驗證。
- 對公開倉的影響：`cache/` 整體**不進 Git**（授權與體量，見
  `docs/dataset-sources.md` §4），因此本 ADR 描述的目錄結構是**研究環境的本機結構**，
  公開版只提供產生它的腳本。README 與 docs 中的指令都以「你先建立這些目錄」為前提。

**English.** The layout is enforced by constants in `src/config.py`, rebuildable artifacts
are excluded from version control, and the whole `cache/` tree stays out of the public
repository — this ADR therefore describes the local research layout that the shipped scripts
recreate.

## Note on the published tree

公開發布版另外做了兩件事（2026-12-01）：

1. 以相對路徑與環境變數取代殘留的本機絕對路徑
   （`inference/webapp/config_webapp.py: _resolve_repo_root()`、
   `scripts/eval/eval_external.py` 的 `CXR_PACK_DIR`／`--pack_dir`）。
2. 移除內部交接與工作區操作紀錄，並把仍屬內部稱謂的註解改寫為中性敘述。

**English.** The publication pass replaced leftover machine-absolute paths with relative
resolution plus environment variables, and rewrote internal-workspace records and
comment-style private references into neutral wording.
