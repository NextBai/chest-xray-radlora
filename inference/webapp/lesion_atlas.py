"""14 類胸部 X 光病灶典型位置知識庫 — 供 LLM 定位推理用。

皇上諭旨(2026-07-02):Findings 應將推論結果與影像一起傳給 Agent 做圖像識別定位,
並給予病灶一般發生位置的知識庫,Agent 依信心度回應。

本知識庫提供每類病灶在 CXR 上的典型發生位置與影像特徵,作為 LLM 定位推理的
先驗知識,避免憑空捏造位置。LLM 仍須以所附影像肉眼判讀為準,知識庫僅供參考。

醫學依據:NIH ChestX-ray14 14 類病理之放射科典型表現(公開教材共識)。
"""
from __future__ import annotations

# 14 類病灶典型位置與影像特徵(中英對照與 CLASSES_14 對齊)
# ponytail: 純資料 dict,單一真源,前後端共用。醫學描述力求精確但簡潔。
LESION_ATLAS: dict[str, dict[str, str]] = {
    "Atelectasis": {
        "zh": "肺擴張不全",
        "typical_sites": "肺周邊或肺底、葉間裂移位處;常見於術後或痰栓阻塞",
        "imaging_features": "線狀或板狀密度增高、體積縮小徵象、縱膈偏移、橫膈抬高",
    },
    "Cardiomegaly": {
        "zh": "心臟擴大",
        "typical_sites": "縱膈腔心臟輪廓;心胸比 > 0.5 為客觀標準",
        "imaging_features": "心臟輪廓擴大、心胸比增加、心尖向外下移位",
    },
    "Consolidation": {
        "zh": "肺實質化",
        "typical_sites": "肺葉或肺段分佈;常見於中下肺野",
        "imaging_features": "均勻實心密度、支氣管氣象(air bronchogram)、邊界不清",
    },
    "Edema": {
        "zh": "肺水腫",
        "typical_sites": "兩側肺門區對稱分佈(蝙蝠翼徵)、中下肺野",
        "imaging_features": "網狀間質紋路增加、Kerley B 線、肺血管模糊、肋膜積液",
    },
    "Effusion": {
        "zh": "肋膜積液",
        "typical_sites": "單側或雙側肋膈角鈍化;量大時包覆肺臟",
        "imaging_features": "肋膈角變鈍、凹面朝上的液面、大量時縱膈偏移",
    },
    "Emphysema": {
        "zh": "肺氣腫",
        "typical_sites": "兩側肺野廣泛分佈;以上肺野為主",
        "imaging_features": "肺野透亮度增加、肺紋稀疏、過度擴張、橫膈扁平、胸骨後间隙增寬",
    },
    "Fibrosis": {
        "zh": "肺纖維化",
        "typical_sites": "兩側中下肺野、肋膜下區;常見網狀分佈",
        "imaging_features": "網狀或蜂巢狀密度、肺體積縮小、牽引性支氣管擴張、肋膜增厚",
    },
    "Hernia": {
        "zh": "橫膈膜疝氣",
        "typical_sites": "一側橫膈(常見左側)、後外側(Bochdalek)或前方(Morgagni)",
        "imaging_features": "橫膈輪廓中斷、腹腔臟器疝入胸腔、含氣腸環",
    },
    "Infiltration": {
        "zh": "肺浸潤",
        "typical_sites": "兩側中下肺野;多灶性分佈",
        "imaging_features": "斑片狀模糊密度、邊界不清、未達實質化程度、可融合",
    },
    "Mass": {
        "zh": "肺腫塊",
        "typical_sites": "肺實質任何區域;單發或多發",
        "imaging_features": "直徑 > 3cm 之圓形密度、邊緣可分葉或毛刺、可能伴鈣化或壞死",
    },
    "Nodule": {
        "zh": "肺結節",
        "typical_sites": "肺實質任何區域;常見上葉;肋膜下或葉間裂",
        "imaging_features": "直徑 < 3cm 之圓形或橢圓密度、邊界清楚、可伴鈣化",
    },
    "Pleural_Thickening": {
        "zh": "肋膜增厚",
        "typical_sites": "沿胸壁內側、肋膈角、葉間裂;常見側胸壁",
        "imaging_features": "胸膜外緣線狀密度增高、邊緣規則、可能伴鈣化",
    },
    "Pneumonia": {
        "zh": "肺炎",
        "typical_sites": "肺葉或肺段分佈;常見中下肺野",
        "imaging_features": "實質化或斑片狀密度、支氣管氣象、容積未縮小(與肺擴張不全區別)",
    },
    "Pneumothorax": {
        "zh": "氣胸",
        "typical_sites": "肺尖至上外側胸膜腔;張力性可擴及全側",
        "imaging_features": "臟層胸膜線外側透亮無肺紋、肺塌陷、縱膈偏移(張力性)",
    },
}


def atlas_for(class_en: str) -> dict[str, str] | None:
    """取得指定類別的典型位置與影像特徵;未知類別回 None。"""
    return LESION_ATLAS.get(class_en)


def atlas_prompt_block(findings: list[dict]) -> str:
    """組知識庫 prompt 區塊:僅含本次推論陽性類別的典型位置參考。

    findings: render_findings 輸出(含 class_en, class_zh, prob, pred)
    回傳多行字串,供 build_prompt 注入。
    """
    positives = [f for f in findings if f["pred"]]
    if not positives:
        return "  - 無陽性發現,無需定位推理。"
    lines = []
    for f in positives:
        atlas = atlas_for(f["class_en"])
        if not atlas:
            continue
        lines.append(
            f"  - {f['class_zh']}({f['class_en']}) 機率 {f['prob']:.1%}:"
            f"典型位置【{atlas['typical_sites']}】;"
            f"影像特徵【{atlas['imaging_features']}】"
        )
    return "\n".join(lines)
