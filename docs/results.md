# 結果、消融與可信度界線 / Results, Ablations & Confidence Bounds

本檔是倉庫內**唯一**的指標來源文件。每一項數字都標註來源產物檔名與樣本數，
並說明該檔是否隨倉發布、如何用倉內腳本重建。

> **僅研究用途**：以下所有指標皆為「影像級多標籤分類」的統計量，**未經過臨床驗證**，
> 不得用於診斷、篩檢或醫療決策。

**English.** Every number here carries its source artifact, sample count, and whether that
artifact ships with the repository. All results are image-level multi-label classification
statistics, **not clinically validated**, and must not be used for diagnosis.

---

## 1. 評估協定 / Evaluation protocol

| 項目 | 設定 | 依據 |
| --- | --- | --- |
| 任務 | 14 類異常與否的多標籤分類（非單選、非localized定位） | `src/config.py: CLASSES_14` |
| Split | **官方 NIH test list**（25,596 張影像），trainval 池另行以病人重切 train/val | `src/data/labels.py: assign_splits`、`patient_disjoint_train_val` |
| 層級 | **image-level**（一張影像一組 14 個機率） | `scripts/eval/eval_reproduce.py` |
| 平均方式 | **macro**：先算每類 AUROC，再取 14 類算術平均（headline 用此值）；另報 **micro**（對展開後的 N×14 全陣列計算） | `eval_reproduce.py`（`per_class_auc`、`roc_auc_score(y.ravel(), probs.ravel())`） |
| 隨機種子 | 42（`torch.manual_seed(SEED)`），單種子結果，除特別說明 | `src/config.py:116` |
| 推論精度 | bf16 autocast + `torch.inference_mode()` | `eval_reproduce.py: score()` |
| 二值化閾值 | 每類 Youden's J（max TPR−FPR）**在 test 集上選取** | `eval_reproduce.py: youden_threshold()` |
| Checkpoint 選擇 | 以 **val** mean AUROC 最佳 epoch（`best.pt`），test 僅在最後跑一次 | `scripts/train/train_lora.py` |

協定上的兩個誠實聲明：

1. Youden 閾值是在 **test** 集上求得的，屬於「樂觀」的操作點，用於展示類別可分性；
   若要有部署意義的閾值，需在 val 上選閾值再於 test 評估（本專案未做，列於
   [`docs/reproduction.md`](reproduction.md) §9 的待辦）。
2. headline 為 **image-level macro AUROC**，**不是 patient-level**，也不是外部獨立中心的
   前瞻驗證。文件若在其他處引用 0.8462，一律附同一口徑。

**English.** Two protocol caveats stated openly: Youden thresholds are taken on the test
set itself (an optimistic operating point), and the headline is image-level macro AUROC —
not patient-level, not an external prospective validation.

---

## 2. Headline 結果 / Headline result

來源產物：`cache/results/eval_reproduce.json`（由 `scripts/eval/eval_reproduce.py` 產生；
**該 JSON 未隨倉發布**，因內含 per-image 陣列與檔名，見
[`docs/dataset-sources.md`](dataset-sources.md) §4）。重建指令見
[`docs/reproduction.md`](reproduction.md) §7。

| 欄位（JSON key） | 值 | 說明 |
| --- | --- | --- |
| `checkpoint_tag` | `r16_all_aug_g37` | LoRA rank 16 · all-linear · augment ON · grid 37 |
| `test_n` | **25,596** | 官方 NIH test 影像數 |
| `target_auc` | 0.8462 | 訓練 run 記錄值（四捨五入至小數點後 4 位） |
| `reproduced_mean_auc` | **0.8461682051163447** | 以 `best.pt` 重跑 test 的實測值（全精度） |
| `macro_auc` | 0.8461682051163447 | 與上同（14 類平均） |
| `micro_auc` | 0.8845131 | 展開 N×14 後的 micro-AUROC |
| `elapsed_sec` | 206.4 | 單張 RTX 5090 全量評估耗時 |

重現差異 Δ = −0.00003 只出現在跟 `target_auc` 0.8462（四位四捨五入）相比時；拿全精度比，
同 run 訓練端 `cache/results/lora_ab_B_attnpool_g37.json` 的 `test_mean_auc` 就是
**0.8461682051163447**，與重跑值逐位相同，所以這不是 bf16 前向的數值抖動，而是引用時
取的位數不同。訓練端同 run 的 val 最佳值為 **0.8748 @ epoch 3**（同檔的
`val_mean_auc`、`best_epoch`）。

**English.** The Δ −0.00003 only exists against `target_auc` 0.8462, which is the
4-decimal rounding. At full precision the same run's training record
(`cache/results/lora_ab_B_attnpool_g37.json`, `test_mean_auc`) is **0.8461682051163447** —
digit for digit what the re-score produces — so the gap is a difference in quoted
precision, not bf16 forward jitter. Validation peaked at 0.8748 @ epoch 3 in that same file.

---

## 3. Per-class AUROC、Youden 閾值與 P/R/F1

同上來源（`eval_reproduce.json` 的 `per_class`），n = 25,596 張影像／split = test。
` positives` 為該類陽性數（`tp + fn`）。

| 類別 | AUROC | Youden 閾值 | Precision | Recall | F1 | Positives |
| --- | --- | --- | --- | --- | --- | --- |
| Atelectasis | 0.8068 | 0.320 | 0.277 | 0.746 | 0.404 | 3,279 |
| Cardiomegaly | 0.9061 | 0.163 | 0.167 | 0.836 | 0.279 | 1,069 |
| Consolidation | 0.7725 | 0.258 | 0.136 | 0.801 | 0.233 | 1,815 |
| Edema | 0.8678 | 0.193 | 0.106 | 0.868 | 0.189 | 925 |
| Effusion | 0.8483 | 0.355 | 0.432 | 0.778 | 0.556 | 4,658 |
| Emphysema | 0.9548 | 0.235 | 0.315 | 0.892 | 0.466 | 1,093 |
| Fibrosis | 0.8643 | 0.160 | 0.058 | 0.814 | 0.108 | 435 |
| Hernia | 0.9482 | 0.081 | 0.056 | 0.849 | 0.104 | 86 |
| Infiltration | **0.7148** | 0.412 | 0.400 | 0.623 | 0.487 | 6,112 |
| Mass | 0.8576 | 0.307 | 0.264 | 0.695 | 0.383 | 1,748 |
| Nodule | 0.8204 | 0.271 | 0.171 | 0.728 | 0.277 | 1,623 |
| Pleural_Thickening | 0.8182 | 0.222 | 0.112 | 0.805 | 0.197 | 1,143 |
| Pneumonia | **0.7575** | 0.160 | 0.045 | 0.750 | 0.085 | 555 |
| Pneumothorax | 0.9092 | 0.264 | 0.364 | 0.861 | 0.511 | 2,665 |
| **macro 平均** | **0.8462** | — | — | — | — | — |

讀表重點：

- **強弱類差距極大**（0.7148 – 0.9548）。強類（Emphysema、Pneumothorax、Cardiomegaly）
  有明確形態學訊號；弱類（Infiltration、Pneumonia、Consolidation、Atelectasis）為瀰漫性、
  邊界不清的病灶，也正是 NLP 標籤噪音最重的類別（見 §8）。
- Youden 閾值普遍偏低（0.08–0.41）且 **Recall 高、Precision 低**：這是疾病盛行率低於
  10 % 時的必然結果，代表模型被推向「少漏抓」而非「少誤報」。
- Hernia 的 AUROC 高（0.9482）但陽性僅 86 張，樣本量不足以支撐該數字作為可靠估計。
- F1 由 Youden 閾值下的 2×2 計數計算，未經閾值優化，因此低盛行率類別（Pneumonia F1 0.085）
  看起來比 AUROC 更差；兩者不可混為一談。

**English.** The spread (0.7148–0.9548) tracks lesion diffuseness and label noise. Low
prevalence (<10 %) forces low Youden thresholds, hence high recall / low precision; F1 at
that operating point is not threshold-optimised and must not be read alongside AUROC as an
equivalent summary.

---

## 4. 消融與演進鏈 / Ablation lineage

全部出自各實驗的結果 JSON（`cache/results/lora_*.json` 的 `test_mean_auc` 欄位；皆為
同一病人不重切分下的 test 25,596、同一 val 8,536）。

| # | 配置 | TEST macro AUROC | 訓練耗時 | 來源檔 |
| --- | --- | --- | --- | --- |
| 0 | Linear probe（frozen CLS 768-d） | 0.7950 | — | `validation_report.json`、`probe_compare.json` |
| 1 | MLP probe（frozen CLS） | 0.8024 | — | `attnpool_compare.json: mlp_cls_baseline_auc` |
| 2 | Frozen + attention-pool（grid 12） | 0.8295 | 90.8 s | `attnpool_compare.json` |
| 3 | LoRA r16 **qv** + cosine（g12） | 0.8421 | 3,670 s | `lora_r16_qv_cosine.json` |
| 4 | LoRA r16 **all-linear** + cosine（g12） | 0.8433 | 5,155 s | `lora_r16_all_cosine.json` |
| 5 | #4 + augment（g12） | 0.8458 | 5,269 s | `lora_r16_all_aug.json` |
| 6 | #5 重跑（同配置，驗證穩定性） | 0.8459 | 5,289 s | `lora_r16_all_aug_v2.json` |
| **7** | **#5 + grid 37（生產 SOTA）** | **0.8462** | 5,290 s | `lora_ab_B_attnpool_g37.json`、`eval_reproduce.json` |

對應貢獻量（同一評估協定下的差值）：

- 凍結 → patch-token attention pooling：**+0.0271**（#2 − #1，`attnpool_compare.json: delta_vs_mlp`）
- + LoRA qv：**+0.0126**（#3 − #2，`lora_r16_qv_cosine.json: delta_vs_frozen`）
- qv → all-linear：**+0.0012**（#4 − #3）
- + 臨床安全增強：**+0.0025**（#5 − #4）
- + grid 12 → 37：**+0.0004**（#7 − #5，見 §5）

**English.** Full lineage with per-step deltas. Two runs of the same augmented config
(#5, #6) land 0.0001 apart, which is the empirical basis for treating the +0.0004 grid gain
in §5 as noise-edge.

---

## 5. 對照實驗：head × grid 2×2（含失敗）

四跑對照（皆 r16 all-linear + augment + cosine，5 epoch，訓練集 77,988）：

| 跑 | Head | Grid | TEST | VAL | Δ vs #5 | 來源檔 |
| --- | --- | --- | --- | --- | --- | --- |
| 基準 | attnpool | 12 | 0.8458 | 0.8745 | — | `lora_r16_all_aug.json` |
| A | GLoRI（14 query） | 12 | 0.8450 | 0.8727 | −0.0008 | `lora_ab_A_glori_g12.json` |
| B | attnpool | 37 | **0.8462** | **0.8748** | **+0.0004** | `lora_ab_B_attnpool_g37.json` |
| C | GLoRI | 37 | 0.8448 | 0.8742 | −0.0010 | `lora_ab_C_glori_g37.json` |

結論（與 `docs/adr/ADR_glori_ab_result.md` 一致）：

- **grid 37 入庫**：零額外成本（池化發生在 forward 之後，不影響顯存與吞吐；實測基準見
  `vram_profile.json`：bs16 = 6.77 GB / 103.8 img/s）。依 B 對基準的 per-class 差值，
  14 類中 **11 升 3 降**，且降幅 ≤0.0007、最大升幅 +0.0016（Pneumonia）——增益極小但方向一致。
  根因：`grid=12` 的池化是 frozen-cache 時代（float16 patch 特徵快取 ~24 GB，見
  `scripts/deliver/archive.py` 頂部記錄）的遺產，
  LoRA 路徑改用 518² 影像快取後池化只是純資訊損失。
- **GLoRI 否定**：同 grid 換 14 疾病專屬 query 反而 **−0.0014（C − B）**。依
  `lora_ab_C_glori_g37.json` 與 B 的 per-class 差值：部分弱類如預期小幅改善
  （Atelectasis +0.0025、Mass +0.0025、Infiltration +0.0019），但另兩個弱類不升反降
  （Pneumonia −0.0056、Consolidation −0.0018），高 AUROC 類崩得更多
  （Hernia −0.0121、Fibrosis −0.0079）。
  14 個 query 稀釋了單共享 query 的注意力集中度，在 ViT-B 等級表徵下淨值為負。
- **單種子警告**：+0.0004 小於同配置重跑的差異尺度（§4 #5 vs #6 = 0.0001，
  且 val 差異達 0.0003），作者在原 ADR 中已註明「需多種子驗證才改預設」。本倉照實呈現，
  不把它寫成穩定增益。

**English.** Grid 37 was adopted at zero cost; the GLoRI head was rejected (−0.0014 at equal
grid) with the per-class mechanism documented. The +0.0004 headline gain sits at the
single-seed noise floor and is explicitly labelled as such.

---

## 6. 失敗與負結果 / Failed and negative experiments

誠實記錄，這些方向**沒有**帶來提升：

| 方向 | 結果 | 判定與後續 | 來源 |
| --- | --- | --- | --- |
| **DINOv3 ViT-L/16 frozen + attn-pool（g12）** | TEST **0.7923**、val 0.8185 | 較 Rad-DINO 凍結基線 **−0.0372**、較 LoRA 最佳 −0.051。網路影像 SSL 表徵在 CXR 上不如醫療領域預訓練；分支封存，程式碼保留但為 gated 模型，他人無法直接重跑 | `cache/results/dinov3_attnpool_g12.json`（產生腳本已歸檔、未隨倉發布） |
| **Teacher soft-label（Rank 2）** | 兩跑 0.8422 / 0.8429 | 皆**低於**同配置基線 0.8433–0.8458，即自我蒸餾未見增益 → 中止該路線。先前的二元 gate（0.5 全滅、Youden+margin 全收）已確立為在 <10 % 盛行率下不適定 | `lora_r16_all_softlabel.json`、`lora_r16_all_softlabel_v2.json`、`teacher_correction.json`（腳本未隨倉發布） |
| **GLoRI 14-query head** | −0.0008 / −0.0010 | 見 §5，方向不再重試（除非換更大 backbone） | 同上 |
| **gradient checkpointing** | VRAM 完全不省（bs16 皆 6.77 GB）且較慢 | 預設關閉，保留 `--grad_ckpt` 開關 | `cache/results/vram_profile.json`、`docs/adr/ADR_lora_v2_robust_perf.md` |
| **bs ≥ 48** | bs64：26.31 GB、**5.9 img/s**（allocator thrashing） | 鎖定 bs=16 | `vram_profile.json` |
| **torch.compile（CUDA Graphs 模式）** | backward 階段 `CUDAGraphs ... overwritten` 失敗 | 僅允許 `mode="default"`；評估路徑的 compile 預設關閉 | `src/config.py:75-85` |
| **ONNX / OpenVINO 移植（NPU 備援）** | `torch.export` 對 mlp 與 attnpool 兩個頭皆 **FAIL**（TorchExportError） | 放棄 NPU 備援路徑，維持 CUDA 單卡 | `cache/results/npu_benchmark.json`、`scripts/tools/npu_benchmark.py` |
| **cleanlab confident-learning 篩標籤** | 86,524 張中 flag 17,653 張（20.4 %），OOS proxy mean AUROC 0.8228 | 僅作為標籤品質診斷，未用於過濾後重訓（判定見 §8：瓶頸是 NLP 標籤本身，不是可移除的離群樣本） | `cache/results/cleanlab_diagnostic.json`（產生腳本已歸檔、未隨倉發布） |

**English.** Eight documented negative or aborted branches, each with its measured cost and
the decision it produced. These are part of the contribution, not decoration.

---

## 7. 資源與吞吐 / Resource profile

來源：`cache/results/vram_profile.json`（`scripts/tools/profile_vram.py` 產生；裝置
NVIDIA GeForce RTX 5090、torch 2.11.0+cu128、CUDA 12.8；warm 3 次、量測 8 次）。

| Batch | grad-ckpt | Peak VRAM | 吞吐 | step |
| --- | --- | --- | --- | --- |
| 16 | off | 6.77 GB | 103.8 img/s | 154 ms |
| 32 | off | 13.28 GB | 84.7 img/s | 378 ms |
| 48 | off | 19.81 GB | 79.2 img/s | 606 ms |
| 64 | off | 26.31 GB | **5.9 img/s** | 10,936 ms |
| 16 | on | 6.77 GB | 82.1 img/s | 195 ms |
| 64 | on | 26.31 GB | 2.9 img/s | 21,765 ms |

全量 5 epoch 訓練實測 **5,290 s ≈ 88 分鐘**（`lora_ab_B_attnpool_g37.json: elapsed_sec`）；
單 run 產出 checkpoint 約 55 MiB（`best.pt`／`latest.pt`）。評估 25,596 張約 206 秒。

**English.** bs=16 is the measured sweet spot; grad-checkpointing saves no VRAM in this
PEFT + ViT configuration while costing throughput. One production run is ~88 minutes.

---

## 8. NLP 標籤天花板分析 / Label-noise ceiling analysis

這是本專案最重要的**負面結論**：瓶頸不在模型容量，而在 NIH ChestX-ray14 的標籤來源
（由Radiology Report 以 NLP 自動抽取）。來源：`cache/results/nlp_ceiling_verify.json`
（由**隨倉發布的** `scripts/eval/nlp_ceiling_verify.py` 讀 `eval_reproduce.npz` 產生）。

| 指標 | 值 | 意義 |
| --- | --- | --- |
| `corr_train_noisy_vs_test_auc` | **−0.697** | 訓練集該類噪音陽性率與 test AUROC 呈中度負相關：標籤越髒，AUROC 越低 |
| `corr_strong_disagree_vs_test_auc` | 0.436 | 「模型強烈反對標籤」的比例與 AUROC 正相關 |
| `mean_strong_support_pct` | 0.0 | 模型幾乎從不「強烈支持」標籤以外的判讀 → 模型是被標籤塑形的函數 |
| `n_flipped_suspects` | 6,509 | 依規則挑出的嫌疑誤標筆數 |
| `model_view_corrected_mean_auc` | **0.9445** | 若把嫌疑誤標翻轉後重新計算的「模型視角」AUROC |
| `ceiling_holds` | true | 判定：天花板成立 |

解讀與界線：0.9445 **不是**模型的真實臨床準確度，而是「若那些標籤是錯的、模型的排序會更好看」
的反事實估算，不能與任何文獻指標直接比較。此分析（連同 §6 的 soft-label 失敗）促成作者在
`docs/adr/ADR_nlp_ceiling_archive.md` 中決定**封存 0.8462 收工**，並指出唯一能突破的方向是
取得 expert 標籤（CheXpert uncertainty、PadChest BBox 等外部信號），本倉未做。

**English.** Label noise, not model capacity, is the binding constraint (corr −0.697; a
counterfactual label-corrected AUROC of 0.9445). The 0.9445 figure is an internal
counterfactual and is **not** comparable to published accuracy numbers.

---

## 9. 外部重抽包泛化測試 / External pack generalisation

`scripts/eval/eval_external.py` 對一組 5,606 張的 NIH14 重抽包做分層評估，依「是否出現在
本專案 train ∪ val」把樣本分成 SEEN 與 HELD-OUT 兩群（來源
`cache/results/eval_external_pack.json`，此 run 用較舊的 `r16_all_cosine` 檢查點，
故基準為 0.8433 而非 0.8462）。

| 群組 | n | mean AUROC |
| --- | --- | --- |
| 全部 | 5,606 | 0.8926 |
| SEEN（訓練或驗證見過 → 洩漏） | 4,313 | 0.9090 |
| HELD-OUT（屬 test 且未參與選模） | 1,293 | **0.8117** |
| SEEN − HELD-OUT 差距 | — | **0.0973** |

必須這樣讀：整體 0.8926 因 77 % 樣本已被訓練看過而**無效**；真正有意義的是 held-out
子群的 **0.8117**，它比 NIH test 上的 0.8433 低 0.032，反映來源分布差異。這也說明
為何本倉不使用該包作為主要成果。另註：該包的「HELD-OUT」仍與 NIH 官方 test 重疊，
因此 0.8117 仍是同資料集內的估計，不是獨立外部驗證。

**English.** Stratified split of an external resample pack: the overall 0.8926 is invalid
because 77 % of the pack was seen in training/val; the honest number is 0.8117 on the
held-out 1,293 images, i.e. −0.032 relative to the NIH test estimate, and still not an
independent external validation.

---

## 10. 與文獻的相對位置 / Positioning against literature（未經本次查證）

`docs/adr/HANDOFF_2026-06-29.md`（本機研究紀錄，未隨倉發布）與
`scripts/deliver/package_final.py` 的註解引用了兩個外界數字：Rad-DINO 官方 linear probe
約 **0.8354**、Ark+ 約 **0.8443**；`ADR_nlp_ceiling_archive.md` 另引 TorchXRayVision
leaderboard 第一位 **0.8580**。**這些數值屬文獻引用，本次文件整理未重新查證原始來源，
亦非本地實測**，僅供理解作者的動機脈絡；引用前請自行核對論文與榜單版本。

**English.** The comparison figures (0.8354 / 0.8443 / 0.8580) are literature references
from the author's notes, not locally measured and not re-verified during this
documentation pass. Cite them only after checking the primary sources.

---

## 11. 可信度界線 / What is and is not trustworthy

已驗證：

- headline 0.8462 有**多檔交叉證據**：`eval_reproduce.json`（重跑）、
  `lora_ab_B_attnpool_g37.json`（訓練記錄）、`infer.py` 與 `scripts/eval/eval_reproduce.py`
  的固定 tag／grid 註解一致。
- `r16_all_aug_g37` 與 `ab_B_attnpool_g37` 是**同一權重**：兩者 `best.pt` 的 SHA256 相同
  （`83f6e301b15b76c35946fa471b6a2c5908a1fd456994330a7cf8c1650f4a5f14`，
  58,132,801 bytes，登記於作者的權重清單 `models/MANIFEST.json`，該清單未隨倉發布；
  取得權重後可用 `sha256sum` 或 `src/utils/checkpoint_hash.py` 自行驗證）。
- 消融表的每個數字都來自單一 run 的結果 JSON，配置欄位（`config`）與腳本預設值相符。

未驗證／需注意：

1. **單種子**：除 §4 #5/#6 外無多種子重複，§5 的 +0.0004 在噪聲邊緣。
2. **評估產物不入倉**：`cache/results/*.json` 與 `cache/figs/*.png` 屬 NIH 衍生資料，
   公開倉只提供產生它們的腳本，因此本檔的數字屬「作者記錄、可由持有資料者重跑複評」。
3. **部分消融的產生腳本已歸檔**：DINOv3、soft-label/teacher、cleanlab 的腳本未隨公開版發布，
   其數字只有結果 JSON 與 ADR 支撐，無法照原樣重跑。
4. **無端到端測試**：`tests/test_smoke.py` 與 webapp 測試是常數、語法與韌性邏輯層級的檢查，
   不驗證推論品質。
5. **無臨床驗證**：沒有放射科醫師盲評、沒有外部醫院資料、沒有前瞻性設計。
6. **文獻對比未複查**：見 §10。

**English.** The headline is multi-source consistent and the checkpoint identity is proven
by SHA256, but: single-seed, evaluation artifacts are not shipped, three ablation branches
lack shipped generating scripts, there is no end-to-end test, and there is no clinical
evaluation of any kind.
