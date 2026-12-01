# chest-xray-radlora — Frozen Rad-DINO + LoRA for 14-class Chest X-ray Multi-label Classification

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![CI](https://github.com/NextBai/chest-xray-radlora/actions/workflows/ci.yml/badge.svg)](https://github.com/NextBai/chest-xray-radlora/actions/workflows/ci.yml)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/radlora-chestxray14)

**繁體中文版：** [README.md](README.md)

> **Research use only · not a medical device · never for clinical diagnosis.** This is a
> research artifact and ablation record; it has no radiologist blinding and no regulatory
> review of any kind.

---

## 1. Abstract

Automatic chest X-ray abnormality classification is constrained by two things: large
medical vision foundation models are expensive to fine-tune (memory and overfitting), and
NIH ChestX-ray14 labels are NLP-extracted from reports, hence noisy. This project keeps
`microsoft/rad-dino` (ViT-B/14, 86M) **frozen** and injects LoRA (rank 16, 3.08 % of the
base parameters) only into its linear layers, then pools the **full 37×37 patch grid** with
a single learnable query and a 768→512→14 head. On the official NIH test split
(**image-level, n = 25,596**) this yields **macro mean AUROC 0.8462** (micro 0.8845),
i.e. **+0.0167** over the frozen attention-pooling baseline of 0.8295
(sources: `cache/results/eval_reproduce.json`, `lora_ab_B_attnpool_g37.json`; commands in
[`docs/reproduction.md`](docs/reproduction.md)).

**Chinese.** 中文同文見 [README.md](README.md) §1。

---

## 2. Key Results

- **Reproduced 0.8462 test macro AUROC** (image-level, official NIH test, n = 25,596,
  seed 42): re-scoring `best.pt` gives the full-precision **0.8461682051163447**, digit for
  digit the `test_mean_auc` recorded by the same training run; the −0.00003 only appears
  against the 4-decimal rounded `target_auc` 0.8462, so it is a rounding artefact rather
  than numerical jitter. Sources: `eval_reproduce.json` and `lora_ab_B_attnpool_g37.json`
  (both carry per-image arrays and are not shipped; the fields are quoted verbatim in
  [`docs/results.md`](docs/results.md) §2).
- **11 ablation/contrast runs, including 4 clearly failed routes** (GLoRI 14-query head,
  teacher soft-labels, DINOv3 ViT-L backbone, ONNX/OpenVINO export) — all with numbers and
  the decision they produced. Inventory in [`docs/results.md`](docs/results.md) §6, §11.
- **Per-class AUROC and Youden thresholds for all 14 classes**: strong classes Emphysema
  0.9548 and Pneumothorax 0.9092 against weak classes Infiltration 0.7148 and Pneumonia
  0.7575, with the diffuseness/label-noise mechanism explained.
  Source: `eval_reproduce.json: per_class`.
- **Diagnosed the NLP label ceiling**: correlation between per-class training label noise
  and test AUROC is **−0.697**, and a label-corrected counterfactual estimate reaches
  0.9445 — which is why the project was archived instead of adding more architecture.
  Sources: `nlp_ceiling_verify.json`, `docs/adr/ADR_nlp_ceiling_archive.md`.
- **Quantified leakage in an external resample pack**: 77 % of its 5,606 images were already
  seen in train/val (SEEN 0.9090), while the held-out subgroup scores **0.8117**
  (−0.032 vs the NIH test estimate). Sources: `eval_external_pack.json`,
  [`docs/results.md`](docs/results.md) §9.
- **Keeps the software deliverable honest**: `pytest` 9 passed, inference suite 33 passed,
  `python -m compileall -q .` exit 0 on the published tree (see §6).

**English.** The headline is reproducible, the failures are documented, and the two numbers
that matter most for interpretation are the −0.697 label-noise correlation and the 0.0973
seen-versus-held-out gap.

---

## 3. Architecture

```mermaid
flowchart LR
  RAW["raw images / 原始影像<br/>NIH ChestX-ray14 1024²"]
  SPLIT["patient-disjoint split / 病人不重切分<br/>GroupShuffleSplit by PatientID"]
  PRE["preprocess / 前處理<br/>518² · CXR norm 0.5307/0.2583"]
  BB["frozen encoder / 凍結編碼器<br/>Rad-DINO ViT-B/14 · 86M"]
  LORA["LoRA adapters / 低秩微調<br/>r16 · all-linear · 2.65M trainable"]
  POOL["patch grid / patch 網格<br/>37×37 tokens (CLS dropped)"]
  HEAD["head / 分類頭<br/>AttentionPoolProbe 768→512→14"]
  PROB["14 probabilities / 14 類機率"]
  YOU["Youden thresholds / 閾值<br/>→ binary preds + P/R/F1"]

  RAW --> PRE --> BB
  RAW --> SPLIT --> BB
  BB --- LORA --> POOL --> HEAD --> PROB --> YOU
```

Three design decisions (tensor shapes and rationale in
[`docs/architecture.md`](docs/architecture.md)):

1. **Freeze first, then inject LoRA.** Every base weight is `requires_grad=False` before PEFT
   adds low-rank matrices on q/k/v/o/fc; only those and the head train. Result: 6.77 GB VRAM
   and 104 img/s at batch 16 on a single card.
2. **Drop CLS, keep patch spatiality.** A CLS linear probe scores 0.8024; feeding patch
   tokens to attention pooling jumps to 0.8295 (+0.0271).
3. **grid 37 instead of 12.** Pooling was a frozen-cache legacy; removing it is free and
   worth +0.0004 — which sits at the single-seed noise floor (see §8) and is labelled as such.

**English.** Node names are bilingual so the diagram renders identically in both READMEs.

---

## 4. Results

Protocol: **official NIH test split, image-level, arithmetic mean of the 14 per-class AUROC
(macro)**, n = 25,596, seed 42, bf16 inference; binarisation uses per-class Youden's J.
Source: `cache/results/eval_reproduce.json`. The full table (with precision/recall and
positives) and its reading notes are in [`docs/results.md`](docs/results.md) §3.

### 4.1 Per-class metrics

| Class | AUROC | Youden thr | F1 | Positives |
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
| **macro mean** | **0.8462** | — | — | 25,596 images |

Micro-averaged AUROC over the flattened N×14 matrix is **0.8845**; the same run peaked at
**0.8748 validation AUROC @ epoch 3** (n = 8,536, `lora_ab_B_attnpool_g37.json`).

### 4.2 Lineage / how the number was built

| Configuration | TEST macro AUROC | Source file |
| --- | --- | --- |
| Linear probe (frozen CLS) | 0.7950 | `validation_report.json` |
| MLP probe (frozen CLS) | 0.8024 | `attnpool_compare.json` |
| Frozen + attention-pool (g12) | 0.8295 | `attnpool_compare.json` |
| LoRA r16 qv + cosine | 0.8421 | `lora_r16_qv_cosine.json` |
| LoRA r16 all-linear | 0.8433 | `lora_r16_all_cosine.json` |
| + clinically safe augmentation | 0.8458 / 0.8459 (rerun) | `lora_r16_all_aug{,_v2}.json` |
| **+ grid 37 (production)** | **0.8462** | `lora_ab_B_attnpool_g37.json` |
| GLoRI head (g12 / g37) | 0.8450 / 0.8448 → rejected | `lora_ab_A_glori_g12.json`, `lora_ab_C_glori_g37.json` |
| DINOv3 ViT-L frozen (ablation) | 0.7923 → negative | `dinov3_attnpool_g12.json` |

**English.** Every row is the output of a script that ships in this repository; the JSON
artifacts themselves are research products, not repository files (§7 and
[`docs/results.md`](docs/results.md) §11).

---

## 5. Quick Start

```bash
# 1) Install (Python 3.12; training side needs the CUDA 12.8 torch track)
git clone https://github.com/NextBai/chest-xray-radlora.git
cd chest-xray-radlora
bash scripts/00_install.sh          # or: pip install -r requirements.txt

# 2) Fetch the weights (one Hugging Face CLI line)
pip install -U "huggingface_hub[cli]"
hf download LawrenceBai/radlora-chestxray14 best.pt --local-dir cache/ckpt/r16_all_aug_g37

# 3) Run: tests need no GPU; inference and evaluation need CUDA + authorized NIH data
pytest                                              # expect 9 passed
python infer.py --image /path/to/your_cxr.png       # bring your own image (none ships here)
python scripts/eval/eval_reproduce.py --limit 64    # smoke evaluation
```

Dataset access and licensing: [`docs/dataset-sources.md`](docs/dataset-sources.md).
Full training and evaluation walkthrough: [`docs/reproduction.md`](docs/reproduction.md).

**English.** Copy-paste ready. No sample image is included, because the previous default was
an actual NIH image whose filename is its image ID.

---

## 6. Testing & CI

| Suite | Command | Measured | Coverage |
| --- | --- | --- | --- |
| Training side (torch-free) | `pytest` | **9 passed** | `tests/test_smoke.py` (8) plus `tests/test_url_allowlist.py` (1): 14-class count and order, normalization constants 0.5307/0.2583, offline backbone fallback present, key hyperparameters, `src/**/*.py` syntax, no Coding Agent files, and every GitHub/Hugging Face link in the Markdown stays on the allowlist |
| Inference side | `cd inference/webapp && pytest` | **33 passed** | config constants, 14-class zh/en certificate mapping and rendering, circuit-breaker states and retry (20 tests), language guard, bridge tests |
| Whole-tree compile | `python -m compileall -q .` | **exit 0** | every Python file |

Measured on **Python 3.12** against the **published tree, which deliberately contains no
dataset and no weights**. The two tests in `test_inference_bridge.py` require torch **and**
a real checkpoint, so `inference/webapp/tests/conftest.py` skips them via
`collect_ignore_glob` instead of failing: the 33-passed figure therefore **excludes** the
bridge tests, which only execute in an environment that has both. CI
(`.github/workflows/ci.yml`) runs two jobs: `core` installs pytest only and executes
`compileall`, the training suite and the **Traditional-Chinese glyph gate**
(`python tools/zh_variant_scan.py`, which scans every text file in the tree — `.md`, `.py`,
`.mmd`, `.yml`, extensionless files such as `.gitignore` and `LICENSE` — and exits 1 on any
simplified-only codepoint); `inference` additionally installs a CPU torch wheel
with numpy/pillow/requests and runs the webapp suite.

**English.** State the skip condition whenever quoting "33 passed" — it is a property of the
public tree, not of a fully provisioned research environment.

---

## 7. Data Licensing

NIH ChestX-ray14 images and labels, the `microsoft/rad-dino` base weights, and every
per-image derivative under `cache/` are governed by their own access terms, so **nothing of
the sort ships in this repository**: code is MIT, weights are distributed through Hugging
Face, and the dataset must be requested from NIH by each user. Details, the exclusion
inventory and regeneration commands: [`docs/dataset-sources.md`](docs/dataset-sources.md).

**English.** One conclusion, one link: no data in Git, weights on the Hub, terms unchanged.

---

## 8. Limitations & Disclaimer

1. **Not clinical.** Research output, **not a medical device**: no radiologist blinding, no
   external hospital data, no prospective design. No output may be used for diagnosis,
   screening or medical decisions. The "certificate" rendered by the demo is a **simulated
   document** whose physician and hospital fields are intentionally blank.
2. **The ceiling is the label set.** NIH14 labels are NLP-extracted. Measured evidence
   (`nlp_ceiling_verify.json`: correlation −0.697; label-corrected counterfactual 0.9445)
   shows the bottleneck is labels, not capacity, so 0.8462 means "agreement with NLP labels".
   The counterfactual is **not** comparable to published accuracy figures.
3. **Reproducibility bounds.** Mostly single-seed (one same-config rerun differs by 0.0001);
   the +0.0004 headline increment over the previous generation is at the noise edge and the
   original ADR already called for multi-seed confirmation. Evaluation JSON/NPZ artifacts and
   figures are not published, so the numbers here are author records that a license holder can
   re-run. Three ablation branches (DINOv3, teacher soft-label, cleanlab) have archived
   generating scripts that do not ship with the public version.
4. **No CPU reproduction.** Training, `infer.py` and the webapp all hard-code
   `DEVICE = "cuda"`; the full run needs an RTX 5090-class card (measured 5,290 s at
   6.77 GB VRAM). There is no hosted demo — a free CPU Space cannot carry it.
5. **Literature comparisons unverified.** Rad-DINO linear probe 0.8354, Ark+ 0.8443 and the
   0.8580 leaderboard figure come from the author's notes and were **not** re-checked against
   primary sources during this documentation pass (`docs/results.md` §10).
6. **Limited generalisation evidence.** The external pack's held-out subgroup scores 0.8117,
   and that pack still overlaps the official NIH test list, so it is **not** independent
   external validation (`docs/results.md` §9).

**English.** These six limits define what the repository may be cited for: a documented,
re-runnable training recipe and its negative results — not clinical performance.

---

## 9. Citation, Roles & License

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

**Authorship.** Experiments, training, evaluation, ablations and documentation were carried
out by the author (GitHub: `NextBai`, Hugging Face: `LawrenceBai`). AI tooling assisted with
file refactoring and prose, while every reported number was checked against in-repo scripts
and result artifacts, including the failed branches.

**License.** Code and documentation are [MIT](LICENSE). That license **does not** extend to
NIH ChestX-ray14 images and labels, the `microsoft/rad-dino` base weights or `facebook/dinov3-*`
(gated terms). The upstream statement is inconsistent — `microsoft/rad-dino` ships an MIT
`LICENSE` on the Hugging Face Hub (checked 2026-12-01) while Microsoft's Azure ML catalogue calls
the same weights research-only — so this project is published for **research use only** under the
stricter reading, and the derived checkpoint inherits that condition.

**Contact.** Questions and issue reports go through GitHub Issues
(`https://github.com/NextBai/chest-xray-radlora/issues`); no e-mail address is listed.

---

## Appendix: documentation index

| File | Contents |
| --- | --- |
| [`docs/architecture.md`](docs/architecture.md) | Bilingual architecture and data flow, tensor shapes, webapp design, sm_120 guardrails |
| [`docs/results.md`](docs/results.md) | Metric protocol, per-class table, ablations, failed branches, confidence bounds |
| [`docs/reproduction.md`](docs/reproduction.md) | Environment, weights, cache, training, evaluation, tests, troubleshooting |
| [`docs/dataset-sources.md`](docs/dataset-sources.md) | Dataset and weight licensing, exclusion inventory, disclaimer |
| [`inference/README.md`](inference/README.md) | Inference demo startup notes |
| `docs/adr/`, `docs/blueprints/` | Historical decision records and design blueprints |
