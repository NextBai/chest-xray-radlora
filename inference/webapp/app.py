"""NIH CXR WebAPP — Flask + SocketIO 主應用。

資料流:
  POST /upload (檔 + sid + 病人資訊)
    → background task:
        model_loading → run_inference → emit inference_result
        → llm_generating → generate_diagnosis(純 Ollama)
        → render_diagnosis → emit diagnosis_complete
  GET / → index.html

進度透過 SocketIO 廣播推送。threading async_mode 免額外依賴(eventlet/gevent),
與 torch CUDA 共存較穩。

已知限制(threading mode): 背景執行緒 emit(to=sid) 投遞失敗,故採廣播。
研究單人單視窗用無併發問題;多視窗會互相收到(研究用可接受)。
"""
from __future__ import annotations

import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from threading import Thread

from flask import Flask, jsonify, render_template, request
from flask_socketio import SocketIO

import diagnosis_template
import inference_bridge
import llm_service
import ollama_status
from config_webapp import (
    ALLOWED_EXTENSIONS, EV_DIAGNOSIS, EV_ERROR, EV_INFER_RESULT, EV_PROGRESS,
    MAX_CONTENT_BYTES, WARMUP_ON_START, WARMUP_TIMEOUT_SEC,
    ensure_upload_dir,
)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_BYTES
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")


# ── Security headers ──────────────────────────────────────────────────────
@app.after_request
def _set_security_headers(response):
    """CSP + security headers (production-grade)."""
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdnjs.cloudflare.com; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; "
        "font-src 'self'; "
        "connect-src 'self' ws: wss:; "
        "frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


# ── Rate limiting (in-memory token bucket per IP) ─────────────────────────
_RATE_LIMIT = 5        # requests per window
_RATE_WINDOW = 60      # seconds
_rate_buckets: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(ip: str) -> bool:
    """Return True if request is allowed (within rate limit)."""
    now = time.monotonic()
    cutoff = now - _RATE_WINDOW
    # prune old entries
    _rate_buckets[ip] = [t for t in _rate_buckets[ip] if t > cutoff]
    if len(_rate_buckets[ip]) >= _RATE_LIMIT:
        return False
    _rate_buckets[ip].append(now)
    return True


# ── 路由 ────────────────────────────────────────────────────────────────
@app.route("/")
def index() -> str:
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    # Rate limit check
    client_ip = request.remote_addr or "unknown"
    if not _check_rate_limit(client_ip):
        return jsonify({"ok": False, "error": "請求過於頻繁,請稍後再試 (5 req/min)"}), 503

    if "file" not in request.files:
        return jsonify({"ok": False, "error": "未收到檔案"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"ok": False, "error": "空檔名"}), 400

    ext = f.filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"ok": False,
                        "error": f"不支援的格式 .{ext},僅 {sorted(ALLOWED_EXTENSIONS)}"}), 400

    sid = request.form.get("sid", "")
    if not sid:
        return jsonify({"ok": False, "error": "缺少 SocketIO sid"}), 400

    raw = f.read()
    if len(raw) > MAX_CONTENT_BYTES:
        return jsonify({"ok": False, "error": "檔案過大"}), 400

    # 存檔給推論用(推論吃檔案路徑)
    upload_dir = ensure_upload_dir()
    saved_name = f"{uuid.uuid4().hex}.{ext}"
    img_path = upload_dir / saved_name
    img_path.write_bytes(raw)

    # 臨床情境(模擬用,可空)
    patient = {
        "chief_complaint": request.form.get("chief_complaint", "").strip(),
        "purpose": request.form.get("purpose", "").strip(),
        "setting": request.form.get("setting", "").strip(),
        "prior_cxr": request.form.get("prior_cxr", "none").strip(),
    }

    # 背景執行,立即回 200
    socketio.start_background_task(
        _process, sid=sid, img_path=str(img_path), filename=f.filename,
        patient=patient, raw=raw,
    )
    return jsonify({"ok": True, "task_id": saved_name})


# ── 背景處理管線 ─────────────────────────────────────────────────────────
def _process(*, sid: str, img_path: str, filename: str,
             patient: dict, raw: bytes) -> None:
    try:
        # 1) 模型載入(首次)
        _emit(EV_PROGRESS, {"stage": "model_loading",
                            "message": "載入推論模型(Rad-DINO LoRA)..."})
        if not inference_bridge.model_status()["loaded"]:
            _emit(EV_PROGRESS, {"stage": "model_loading",
                                "message": "首次載入約 10-15 秒,請稍候..."})

        # 2) 推論
        _emit(EV_PROGRESS, {"stage": "inferencing",
                            "message": "執行 14 類胸部X光異常偵測..."})
        result = inference_bridge.run_inference(img_path)
        findings = diagnosis_template.render_findings(result["probs"], result["preds"])
        _emit(EV_INFER_RESULT, {
            "findings": findings,
            "ckpt_tag": result["ckpt_tag"],
            "positive_count": sum(1 for f in findings if f["pred"]),
        })

        # 3) LLM 生成診斷書內容(純 Ollama)
        _emit(EV_PROGRESS, {"stage": "llm_generating",
                            "message": "本地 LLM(gemma4)生成診斷報告..."})
        gem = llm_service.generate_diagnosis(raw, findings)

        # 4) 套台灣診斷書模板
        _emit(EV_PROGRESS, {"stage": "rendering",
                            "message": "組裝台灣格式診斷書..."})
        diag = diagnosis_template.render_diagnosis(
            findings=findings,
            llm_content=gem,
            patient=patient,
            image_name=filename,
            issued_date=datetime.now().strftime("%Y年%m月%d日"),
        )
        _emit(EV_DIAGNOSIS, diag)
        _emit(EV_PROGRESS, {"stage": "done", "message": "完成"})

    except Exception as e:  # noqa: BLE001
        # 友善化常見錯誤訊息(尤其 Ollama 連線類)
        import requests as _req
        from ollama_resilience import CircuitOpenError
        if isinstance(e, CircuitOpenError):
            msg = f"🛑 Ollama 連線熔斷:{e}\n請稍候 30 秒後重試,或確認 ollama serve 已啟動"
        elif isinstance(e, _req.ConnectionError):
            msg = f"⚠️ 無法連線 Ollama({_req.ConnectionError.__name__})\n請在終端機執行:ollama serve\n確認 11434 端口已開"
        elif isinstance(e, _req.Timeout):
            msg = f"⏱️ Ollama 回應逾時(>{180}s)\n本地 26B 模型可能過慢,可考慮換較小模型"
        else:
            msg = f"{type(e).__name__}: {e}"
        _emit(EV_ERROR, {"message": msg})
    finally:
        # 清理暫存(推論已完,原始 bytes 已送 Ollama)
        try:
            Path(img_path).unlink(missing_ok=True)
        except Exception:
            pass


def _emit(event: str, data) -> None:
    """廣播事件。threading mode 背景執行緒 emit(to=sid) 投遞失敗,故廣播。

    sid 參數保留於 _process 呼叫端以備未來改 eventlet/gevent 後恢復定點投遞。
    """
    socketio.server.emit(event, data, namespace="/")


# ── 暖啟 helper(背景 thread 跑,emit model_status 給前端)─────────
def _warmup_and_emit() -> None:
    """背景 thread:跑 inference_bridge._HOLDER.warmup(),emit model_status。

    30s timeout 內完成 → state=ready;超時或失敗 → state=failed(仍 emit,
    App 仍可服務,首請求走 lazy-load 既有路徑)。
    """
    socketio.server.emit("model_status", {
        "state": "warming",
        "message": "背景暖啟推論模型(預估 10-15s)...",
    }, namespace="/")
    result: dict = {}

    def _run():
        try:
            start = time.perf_counter()
            inference_bridge._HOLDER.warmup()
            result["ok"] = inference_bridge._HOLDER._warmed
            result["elapsed_sec"] = time.perf_counter() - start
        except Exception as e:  # noqa: BLE001
            result["ok"] = False
            result["err"] = f"{type(e).__name__}: {e}"

    t = Thread(target=_run, daemon=True)
    t.start()
    t.join(timeout=WARMUP_TIMEOUT_SEC)
    if t.is_alive():
        socketio.server.emit("model_status", {
            "state": "failed",
            "message": f"暖啟超過 {WARMUP_TIMEOUT_SEC}s timeout,首請求將走 lazy-load",
        }, namespace="/")
        return
    if result.get("ok"):
        socketio.server.emit("model_status", {
            "state": "ready",
            "message": "模型已就緒",
            "elapsed_sec": round(result["elapsed_sec"], 1),
        }, namespace="/")
    else:
        socketio.server.emit("model_status", {
            "state": "failed",
            "message": f"暖啟失敗:{result.get('err', 'unknown')},首請求將走 lazy-load",
        }, namespace="/")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NIH CXR WebAPP")
    parser.add_argument("--production", action="store_true",
                        help="Use gunicorn instead of Flask dev server")
    cli_args = parser.parse_args()

    if WARMUP_ON_START:
        socketio.start_background_task(_warmup_and_emit)
    ollama_status.start(socketio)

    if cli_args.production:
        try:
            import gunicorn  # noqa: F401
            print("WARNING: --production mode. Use gunicorn directly for best results:")
            print("  gunicorn -k socketio.GeventSocketIOWorker -w 1 app:app")
            print("Falling back to Flask dev server (NOT recommended for production).")
        except ImportError:
            print("WARNING: gunicorn not installed. Install with: pip install gunicorn")
    else:
        print("WARNING: Running in development mode. Use --production for deployment.")

    socketio.run(app, host="0.0.0.0", port=8080, debug=False, allow_unsafe_werkzeug=True)
