"""LLM 服務 — 本地 Ollama 單一後端。

設計決策(2026-07-02):純本地 Ollama(gemma4:26b-a4b-it-qat,vision capability),
移除雲端 Gemini fallback 與 API key。Ollama 失敗即 raise,由上層 _process 報錯。

單一真源:
  - build_prompt(findings) 為唯一 prompt 來源,避免漂移。
  - 權重原則(設計決策):推論模型結果 > 圖片視覺判讀。推論的陽性/陰性判定為主要
    診斷依據,影像僅供輔助描述特徵,不得推翻推論判定。

Ollama 原生 API(免 ollama Python 套件,用已安裝之 requests):
  POST http://localhost:11434/api/chat
  {model, messages:[{role,content,images:[b64]}], format:<json_schema>,
   stream:false, options:{temperature, top_p}}
  → response.message.content 為 JSON 字串(因 format 強制結構化)。
"""
from __future__ import annotations

import base64
import json
import logging
import re
from typing import Any

import requests

import lesion_atlas
from config_webapp import (
    LLM_TEMPERATURE, LLM_TIMEOUT, LLM_TOP_P, OLLAMA_MODEL, OLLAMA_URL,
)
from ollama_resilience import call_with_breaker

logger = logging.getLogger(__name__)

# decoder 重複迴圈偵測:同 2-20 字短字串相鄰出現 ≥3 完整單元(= 4+ 視覺次,末次常截斷無尾綴)。
# 偵測即視為 Ollama 生成失敗,raise 報錯,不讓使用者看到迴圈輸出。
# 閾值 {2,}:醫學正文不會相鄰重複同短串 3 次,無誤判;decoder 迴圈動輒百次必中。
_REP_RE = re.compile(r"(.{2,20}?)\1{2,}")

def _has_repetition(text: str) -> bool:
    """回傳 True 若文字含 decoder 重複迴圈模式。"""
    return bool(_REP_RE.search(text or ""))


# 語言純度守衛:簡體字常見字 / 連續英文字(學術名詞除外) / 夾雜他國文字
# 學術名詞白名單(可保留英文):放射科常見英文,首次出現應加中文括號,但若僅個別字不攔截
_ALLOWED_EN_TERMS = {
    "PA", "AP", "CT", "MRI", "DICOM", "PACS", "HIS", "RIS",
    "view", "lobe", "hilum", "pleura", "alveolar", "bronchi", "bronchial",
    "mediastinum", "diaphragm", "cardiac", "thoracic", "Silhouette",
    "ROC", "AUROC", "AU",
    "follow", "up",  # follow-up 拆開
}
# 簡體字特徵字(高辨識度,出現即視為違規)
# 只列「簡繁不同」的字;同形字不列
# zh-variant:allow-begin —— 這個清單是語言純度守衛的比對資料,本體就必須是簡體碼位;
# 改成繁體會讓 _lang_violation() 偵測不到簡體輸出,所以對繁簡字形閘門豁免。
_SIMPLIFIED_HINTS = {
    # 簡→繁: 证/证→證, 视→視, 图→圖, 经→經, 动→動, 实→實, 发→發,
    # 类→類, 体→體, 们→們, 会→會, 应→應, 对→對, 过→過, 还→還,
    # 进→進, 让→讓, 给→給, 种→種, 关→關, 点→點, 区→區, 医→醫,
    # 专→專, 检→檢, 显→顯, 质→質, 颜→顏, 脏(繁=髒/臟), 脑→腦(同),
    # 镜→鏡
    "证", "视", "图", "经", "动", "实", "发", "类", "体",
    "们", "会", "应", "对", "过", "还", "进", "让", "给", "种",
    "关", "点", "区", "医", "专", "检", "显", "质", "颜", "镜",
    # 大陸醫學譯名(簡繁同形也列,因為用法不同)
    "肺纹", "脑梗", "血常规", "心电图", "心衰", "冠脉",
    # 簡→繁 其它放射科常見
    "骨", "肿", "瘤", "疗", "诊", "床", "护", "药", "証", "证", "視", "图", "經", "動", "实",
}
# zh-variant:allow-end
# 他國文字(非中英)
_NON_CJK_NON_ASCII = re.compile(r"[぀-ゟ゠-ヿ㐀-䶿가-힯]")


def _lang_violation(text: str) -> str | None:
    """回傳違規原因字串(若符合語言規範),否則 None。

    規則(2026-07-27 設計決策:除學術名詞外,一律繁體中文):
      1. 簡體字特徵字 → 違規
      2. 連續 3 個以上英文字(非白名單)→ 違規
      3. 出現非中英文字(日韓等)→ 違規
    """
    if not text:
        return None
    # 1. 簡體字特徵
    for ch in _SIMPLIFIED_HINTS:
        if ch in text:
            return f"簡體字或大陸譯名:{ch!r}"
    # 2. 連續英文字
    for m in re.finditer(r"[A-Za-z]+", text):
        token = m.group()
        if token not in _ALLOWED_EN_TERMS and len(token) >= 3:
            return f"連續英文字(非學術名詞白名單):{token!r}"
    # 3. 非中英
    if _NON_CJK_NON_ASCII.search(text):
        return "夾雜非中英文字(日韓等)"
    return None


# ── 結構化輸出 JSON schema(Ollama format 用)──
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "impression": {
            "type": "string",
            "description": "放射科影像印象,50-120字,繁體中文,綜合推論結果與影像所見",
        },
        "report": {
            "type": "string",
            "description": "胸部X光檢查報告,150-300字,繁體中文,逐項描述各陽性發現的影像特徵與位置",
        },
        "recommendation": {
            "type": "string",
            "description": "臨床建議與後續處置,繁體中文,條列或短段落",
        },
        "severity": {
            "type": "string",
            "enum": ["normal", "mild", "moderate", "severe"],
            "description": "整體嚴重度評估",
        },
    },
    "required": ["impression", "report", "recommendation", "severity"],
}


def build_prompt(findings: list[dict[str, Any]]) -> str:
    """組 prompt:角色 + 推論結果 + 輸出要求(推論權重 > 圖片視覺)。

    唯一 prompt 真源。14 類機率中已標 [陽性],不另列陽性清單,避免重複輸入。
    """
    all_lines = "\n".join(
        f"  - {f['class_zh']}({f['class_en']}): {f['prob']:.3f}"
        + (" [陽性]" if f["pred"] else "")
        for f in findings
    )
    # 陽性病灶典型位置知識庫(供 Agent 圖像識別定位參考,非硬性約束)
    atlas_block = lesion_atlas.atlas_prompt_block(findings)

    return f"""你是台灣執業放射線科主治醫師,以繁體中文撰寫診斷證明書影像檢查報告。學術名詞(PA view、lobe、hilum、CT 等)可保留英文。

【推論模型】Rad-DINO LoRA,14 類多標籤分類。位置須肉眼判讀影像,無法定位則如實說明,嚴禁捏造。

【14類機率(標 [陽性] 者為推論判定異常)】
{all_lines}

【陽性病灶典型位置參考(供你定位,非硬性)】
{atlas_block}

【規範】
1. 推論陽性/陰性為最高權重:impression 不得增列或刪除推論陽性清單;影像僅輔助,與推論不一致僅得於 report 末尾「肉眼複閱備註:」客觀陳述。
2. report 逐項描述每個陽性(機率高→低),含病灶名+機率+信心度(≥0.5高/0.3-0.5中/<0.3低)+肉眼定位;recommendation 每條對應具體陽性與後續動作,禁止免責廢話。無陽性給例行追蹤。
3. 嚴禁編造症狀病史。severity 依陽性數量/機率:normal/mild/moderate/severe。

直接輸出 JSON。"""


def _ollama_generate(image_b64: str, prompt: str) -> dict[str, Any]:
    """呼叫本地 Ollama 原生 API,結構化輸出(經 CB + retry 守衛)。

    images 接受 base64 字串(無 data: 前綴)。format=<schema> 強制 JSON 結構。
    think=False:gemma4:26b-a4b-it-qat 為 thinking 模型,預設會將輸出放入 thinking
    欄位而 content 留空(配合 format=schema 時 content 恆空 → json.loads 崩)。
    關閉思考強制直接產出結構化 content。
    decoder 抑制:repeat_penalty 1.3 + repeat_last_n 256 打斷重複迴圈;
    num_predict 2048 為安全上限(正常報告約 1000-1500 token 可完整生成)。

    連線層容錯:封裝在 call_with_breaker() — 失敗自動 retry 2 次 (1s/2s),
    連續失敗 3 次觸發 CB OPEN 30s。CB OPEN 時直接 raise CircuitOpenError,
    由上層 _process 報錯給前端。
    """

    def _do_request() -> dict[str, Any]:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
                "format": _SCHEMA,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": LLM_TEMPERATURE,
                    "top_p": LLM_TOP_P,
                    "repeat_penalty": 1.3,
                    "repeat_last_n": 256,
                    "num_predict": 2048,
                },
            },
            timeout=LLM_TIMEOUT,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        parsed = json.loads(content)   # format=schema 保證為合法 JSON
        # 輸出守衛:重複迴圈偵測即 raise(純 Ollama 無 fallback,由上層報錯)。
        # NOTE: 簡體字 gate 已依設計決策移除(無 fallback 下攔截即終止,不放行)。
        for field in ("impression", "report", "recommendation"):
            val = parsed.get(field, "")
            if _has_repetition(val):
                raise RuntimeError(f"Ollama decoder 重複迴圈偵測於 {field}")
            # 語言純度:僅警告、不 raise(讓 LLM 有彈性空間)
            violation = _lang_violation(val)
            if violation:
                logger.warning(f"語言純度警告於 {field}:{violation}")
        # NOTE: 只取 schema 所需欄位,避免模型多輸出雜項
        return {k: parsed[k] for k in ("impression", "report", "recommendation", "severity")
                if k in parsed}

    return call_with_breaker(_do_request)


def generate_diagnosis(image_bytes: bytes,
                       findings: list[dict[str, Any]]) -> dict[str, Any]:
    """多模態生成診斷書內容(純 Ollama)。

    回傳 {impression, report, recommendation, severity, _backend}。
    Ollama 失敗(含 decoder 迴圈偵測)即 raise,由上層 _process 報錯。
    """
    prompt = build_prompt(findings)
    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    result = _ollama_generate(image_b64, prompt)
    result["_backend"] = f"Ollama · {OLLAMA_MODEL}"
    logger.info("LLM 生成完成(Ollama)")
    return result
