"""台灣診斷證明書模板 — 結構化欄位定義與渲染。

依健保署與醫界慣例之診斷書格式,學術研究驗證用。所有醫師/醫院資訊
皆空白佔位(禁止偽造)。render_diagnosis 將推論結果 + LLM 生成內容組裝成
可前端渲染的結構化 dict。LLM 後端為純 Ollama,透過 _backend 欄位追溯顯示。

14 類 NIH 病名中英對照(放射科報告慣用)在此集中定義,供前後端共用。
"""
from __future__ import annotations

from typing import Any

from config_webapp import HOSPITAL, PHYSICIAN

# ── 14 類中英文對照(與 src/config.CLASSES_14 順序一致)────────────────
# ponytail: 順序刻意與 CLASSES_14 對齊,避免另建對照表時錯位。
CLASS_ZH: dict[str, str] = {
    "Atelectasis": "肺擴張不全",
    "Cardiomegaly": "心臟擴大",
    "Consolidation": "肺實質化",
    "Edema": "肺水腫",
    "Effusion": "肋膜積液",
    "Emphysema": "肺氣腫",
    "Fibrosis": "肺纖維化",
    "Hernia": "橫膈膜疝氣",
    "Infiltration": "肺浸潤",
    "Mass": "肺腫塊",
    "Nodule": "肺結節",
    "Pleural_Thickening": "肋膜增厚",
    "Pneumonia": "肺炎",
    "Pneumothorax": "氣胸",
}


def render_findings(probs: dict[str, float],
                    preds: dict[str, bool]) -> list[dict[str, Any]]:
    """14 類推論 → 排序後的發現清單(陽性優先,餘按機率降序)。

    每筆加 is_key_finding 標記:前 1-2 個最高機率的陽性為「主要陽性」,
    供前端證書高亮用。門檻以 Youden 為準(等同 pred 條件),不再用 0.5 額外門檻,
    避免「有陽性但無 key_finding」的不一致。
    """
    rows = []
    for name, p in probs.items():
        rows.append({
            "class_en": name,
            "class_zh": CLASS_ZH.get(name, name),
            "prob": round(float(p), 4),
            "pred": bool(preds.get(name, False)),
        })
    # 陽性在前,同群組內按機率降序
    rows.sort(key=lambda r: (not r["pred"], -r["prob"]))
    # 標記前 1-2 個陽性為 key finding(以 Youden 閾值為準,不再用 0.5 硬門檻)
    key_count = 0
    for r in rows:
        r["is_key_finding"] = False
        if r["pred"] and key_count < 2:
            r["is_key_finding"] = True
            key_count += 1
    return rows


def render_diagnosis(*, findings: list[dict[str, Any]],
                     llm_content: dict[str, Any],
                     patient: dict[str, str],
                     image_name: str,
                     issued_date: str) -> dict[str, Any]:
    """組裝完整台灣診斷書結構。

    findings: render_findings 輸出
    llm_content: llm_service 回傳的 {impression, report, recommendation,
        severity, _backend}
    patient: {name, sex, age, mrn} 前端傳入(研究用,可空)
    """
    positives = [f for f in findings if f["pred"]]
    # 臨床診斷帶機率(信心度):每個陽性附機率百分比,可追溯
    if positives:
        primary_dx = "、".join(
            f"{f['class_zh']}({f['prob']*100:.1f}%)" for f in positives
        )
    else:
        primary_dx = "未檢出 14 類典型異常(信心度閾值過濾)"
    backend_label = llm_content.get("_backend", "Ollama")

    return {
        "hospital": HOSPITAL,
        "physician": PHYSICIAN,
        "context": {
            "chief_complaint": patient.get("chief_complaint", ""),
            "purpose": patient.get("purpose", ""),
            "setting": patient.get("setting", ""),
            "prior_cxr": patient.get("prior_cxr", "none"),
        },
        "issued_date": issued_date,
        "image_name": image_name,
        "primary_diagnosis": primary_dx,
        "findings": findings,
        "positive_count": len(positives),
        "impression": llm_content.get("impression", ""),
        "report": llm_content.get("report", ""),
        "recommendation": llm_content.get("recommendation", ""),
        "llm_backend": backend_label,
        "physician_review": {
            "status": "draft",       # draft / approved / disputed
            "comment": "",
            "edited_impression": "",
            "edited_report": "",
            "edited_recommendation": "",
        },
        "disclaimer": (
            "本診斷書由人工智慧輔助生成(Rad-DINO LoRA 推論模型 + "
            f"{backend_label} 語言模型),僅供學術研究驗證使用,非正式醫療診斷,"
            "不得作為臨床診療或法律依據。AI 草稿須經執業醫師覆核後方可使用。"
        ),
    }
