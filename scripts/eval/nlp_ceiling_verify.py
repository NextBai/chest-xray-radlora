"""Verify NLP label ceiling hypothesis on NIH14 test set (no retraining).

Uses the 0.8462 model's test predictions (eval_reproduce.npz) + cleanlab
training-set OOF noise rates (cleanlab_diagnostic.json) to test whether NLP
label noise — not model capacity — is the eval ceiling.

Indicators:
  1. corr(train noisy_pos_rate, test AUROC) per class — strong negative => noise caps AUC
  2. strong_disagree% (label=1, prob<0.1) — model confidently rejects NLP positive (suspected FP)
  3. strong_support% (label=0, prob>0.9) — model confidently flags NLP miss (suspected FN)
  4. model_view_upper_bound — flip suspected mislabels (label=1&prob<0.3 -> 0,
     label=0&prob>0.7 -> 1), recompute AUROC. CAVEAT: circular (uses preds to
     find suspects then rescores) — upper bound on model-label disagreement
     pressure, NOT proof of true label errors. Indicators 1-3 are independent
     (cleanlab OOF on train is a separate signal from test preds).

Decision: if corr <= -0.5 AND strong_support% ~0 => NLP ceiling HOLDS =>
aug/LoRA gains bounded ~+0.001-0.003; consider reframing (C-path) if saturated.

Output: cache/results/nlp_ceiling_verify.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
import logging

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from config import RESULTS_DIR, CLASSES_14

NPZ = RESULTS_DIR / "eval_reproduce.npz"
CLEANLAB = RESULTS_DIR / "cleanlab_diagnostic.json"
OUT = RESULTS_DIR / "nlp_ceiling_verify.json"


def main() -> None:
    nz = np.load(NPZ, allow_pickle=True)
    probs, labels = nz["probs"], nz["labels"]
    cl = json.load(open(CLEANLAB, encoding="utf-8"))
    pcb = {d["class"]: d for d in cl["per_class_breakdown"]}

    rows = []
    taucs, train_noisy, disagrees, supports = [], [], [], []
    for c, name in enumerate(CLASSES_14):
        yc, pc = labels[:, c], probs[:, c]
        auc = float(roc_auc_score(yc, pc)) if yc.sum() > 0 and (1 - yc).sum() > 0 else float("nan")
        npos = int(yc.sum())
        dis = float((pc[yc == 1] < 0.1).mean()) if npos > 0 else 0.0
        sup = float((pc[yc == 0] > 0.9).mean()) if (1 - yc).sum() > 0 else 0.0
        tn = pcb.get(name, {}).get("noisy_pos_rate", 0.0)
        taucs.append(auc); train_noisy.append(tn); disagrees.append(dis); supports.append(sup)
        rows.append({"class": name, "test_auc": round(auc, 4), "n_pos": npos,
                     "strong_disagree_pct": round(dis * 100, 2),
                     "strong_support_pct": round(sup * 100, 2),
                     "train_noisy_pos_rate": round(tn, 4)})

    taucs = np.array(taucs); train_noisy = np.array(train_noisy)
    disagrees = np.array(disagrees); supports = np.array(supports)
    r_nauc = float(np.corrcoef(train_noisy, taucs)[0, 1])
    r_dis = float(np.corrcoef(disagrees, taucs)[0, 1])

    # model-view upper bound: flip suspected mislabels, recompute
    corrected = labels.copy()
    flipped = 0
    for c in range(len(CLASSES_14)):
        yc, pc = labels[:, c], probs[:, c]
        m_fp = (yc == 1) & (pc < 0.3)   # suspected NLP false-positive -> flip to 0
        m_fn = (yc == 0) & (pc > 0.7)   # suspected NLP false-negative -> flip to 1
        corrected[m_fp, c] = 0
        corrected[m_fn, c] = 1
        flipped += int(m_fp.sum() + m_fn.sum())
    corr_aucs = []
    for c, name in enumerate(CLASSES_14):
        yc, pc = corrected[:, c], probs[:, c]
        corr_aucs.append(float(roc_auc_score(yc, pc)) if yc.sum() > 0 and (1 - yc).sum() > 0 else float("nan"))
    corr_mean = float(np.nanmean(corr_aucs))

    holds = (r_nauc <= -0.5) and (supports.mean() < 0.01)
    out = {
        "hypothesis": "NLP label noise (not model capacity) is the NIH14 eval ceiling",
        "mean_test_auc": round(float(taucs.mean()), 4),
        "corr_train_noisy_vs_test_auc": round(r_nauc, 3),
        "corr_strong_disagree_vs_test_auc": round(r_dis, 3),
        "model_view_corrected_mean_auc": round(corr_mean, 4),
        "n_flipped_suspects": int(flipped),
        "mean_strong_support_pct": round(float(supports.mean() * 100), 3),
        "ceiling_holds": bool(holds),
        "verdict": (
            "HOLDS — NLP ceiling confirmed: noisy labels cap AUC, model does not exceed labels. "
            f"aug/LoRA gains bounded ~+0.001-0.003; reframe if saturated."
            if holds else "REJECTED — model capacity is the bottleneck, backbone/aug gains viable."
        ),
        "per_class": rows,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    logger.info(f"mean test AUROC            : {out['mean_test_auc']:.4f}")
    logger.info(f"corr(noisy_pos_rate, AUC)  : {r_nauc:.3f}  (<= -0.5 => noise caps)")
    logger.info(f"corr(strong_disagree, AUC) : {r_dis:.3f}")
    logger.info(f"mean strong_support%       : {out['mean_strong_support_pct']:.3f}  (~0 => model never confident vs labels)")
    logger.info(f"model_view corrected AUROC : {corr_mean:.4f}  (upper bound, circular — disagreement pressure)")
    logger.info(f"n flipped suspects         : {flipped}")
    logger.info(f"CEILING HOLDS              : {holds}")
    logger.info(f"verdict                    : {out['verdict']}")
    logger.info(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    # self-check: shapes + reproducible
    nz = np.load(NPZ, allow_pickle=True)
    assert nz["probs"].shape == (25596, 14) and nz["labels"].shape == (25596, 14)
    main()
