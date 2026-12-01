"""_lang_violation smoke test — 守衛僅警告不 raise,測試只驗純函式。"""
import pytest

from llm_service import _lang_violation


# 5 個 smoke case,涵蓋 4 種違規 + 1 個 pass
# zh-variant:allow-begin —— 「簡體字」那條 case 的輸入必須真的是簡體字形,守衛才有東西可擋;
# 把它改成繁體等於把測試對象自己刪掉。理由與 llm_service.py 的 _SIMPLIFIED_HINTS 同一條。
SMOKE_CASES = [
    ("左下葉實質化", None, "純繁中 → pass"),
    ("PA view 顯示肺浸潤", None, "學術名詞白名單 → pass"),
    ("Cardiomegaly 91%", "連續英文字", "Cardiomegaly > 3 字 → 違規"),
    ("肺纹增多", "簡體字", "大陸譯名 → 違規"),
    ("肋膜積液,需 CT", None, "學術名詞 CT 白名單 → pass"),
]
# zh-variant:allow-end


@pytest.mark.parametrize("text,expect_keyword,reason", SMOKE_CASES)
def test_lang_violation_smoke(text, expect_keyword, reason):
    v = _lang_violation(text)
    if expect_keyword is None:
        assert v is None, f"text={text!r} 應 pass,但回傳 {v} ({reason})"
    else:
        assert v is not None and expect_keyword in v, f"text={text!r} 應含 {expect_keyword},實際 {v} ({reason})"
