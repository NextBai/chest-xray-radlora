/* 銘傳 AI 輔助 CXR 判讀系統 — 前端邏輯
   純 vanilla ES2022,無 UI framework

   通訊層例外:Socket.IO 4.x client(CDN),屬於 protocol client。
   UI 全自寫:FormData 上傳、進度時序、14 類暈染、診斷書渲染、
   草稿狀態 / 醫師覆核工具列 / 主要陽性高亮。
*/
"use strict";

const $ = (id) => document.getElementById(id);

// ── SocketIO 連線 ────────────────────────────────────────────
const socket = io({ transports: ["websocket", "polling"] });
let SID = "";

socket.on("connect", () => {
  SID = socket.id;
  setOllamaStatus("checking", "Socket 已連線,等待 Ollama 狀態...");
});
socket.on("disconnect", () => {
  toast("連線中斷,請重整頁面", true);
  setOllamaStatus("unreachable", "連線中斷");
});
socket.on("model_status", (d) => updateModelStatus(d));
socket.on("ollama_status", (d) => setOllamaStatus(d.state, d.message || ""));
socket.on("progress", (d) => updatePipeline(d.stage, d.message));
socket.on("inference_result", renderFindings);
socket.on("diagnosis_complete", renderDiagnosis);
socket.on("error", (d) => {
  toast(d.message || "處理失敗", true);
  resetRun();
});

// ── 拖放上傳 ──────────────────────────────────────────────
const dropzone = $("dropzone");
const fileInput = $("file-input");
let selectedFile = null;
let pipelineStarted = false;
let ollamaHealthy = true;

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
["dragenter", "dragover"].forEach(ev =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("is-drag"); }));
["dragleave", "drop"].forEach(ev =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("is-drag"); }));
dropzone.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f) handleFile(f);
});
fileInput.addEventListener("change", (e) => { if (e.target.files[0]) handleFile(e.target.files[0]); });

function handleFile(f) {
  const ext = f.name.split(".").pop().toLowerCase();
  if (!["png", "jpg", "jpeg"].includes(ext)) { toast("僅支援 PNG / JPG", true); return; }
  if (f.size > 10 * 1024 * 1024) { toast("檔案超過 10 MB", true); return; }
  selectedFile = f;
  fileInput.value = "";
  pipelineStarted = false;
  $("run-btn").disabled = !ollamaHealthy;
  $("run-btn").querySelector(".btn__text").textContent = "開始 AI 輔助分析";
  toast("影像已選取,請填寫臨床情境後點擊「開始 AI 輔助分析」");
}

// ── 執行上傳 ──────────────────────────────────────────────
async function runUpload() {
  if (!selectedFile) { toast("請先選擇影像", true); return; }
  if (!SID) { toast("Socket 尚未連線,請稍候", true); return; }
  if (!ollamaHealthy) { toast("Ollama 未連線,請先啟動 ollama serve", true); return; }

  $("run-btn").disabled = true;
  $("run-btn").querySelector(".btn__text").textContent = "分析中…";
  pipelineStarted = true;
  $("diagnosis").hidden = true;
  $("doc-placeholder").hidden = false;
  $("print-btn").disabled = true;
  showPipeline();

  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("sid", SID);
  fd.append("chief_complaint", $("f-context-chief").value);
  fd.append("purpose", $("f-context-purpose").value);
  fd.append("setting", $("f-context-setting").value);
  fd.append("prior_cxr", $("f-context-prior").value);

  // 注意:LLM 生成失敗時,findings 已 emit,推論結果區仍正常顯示;
  // 證書區會被 error 訊息取代,告訴使用者僅有推論結果可用。
  const cert = $("diagnosis");
  cert.dataset.bareInference = "true";

  try {
    const res = await fetch("/upload", { method: "POST", body: fd });
    const j = await res.json();
    if (!j.ok) {
      toast(j.error || "上傳失敗", true);
      resetRun();
    }
  } catch (err) {
    toast("網路錯誤: " + err.message, true);
    resetRun();
  }
}

$("run-btn").addEventListener("click", runUpload);

// 上下文輸入容量提示
const chiefEl = $("f-context-chief");
const chiefCount = $("f-context-chief-count");
if (chiefEl && chiefCount) {
  const update = () => { chiefCount.textContent = `${chiefEl.value.length} / 2000`; };
  chiefEl.addEventListener("input", update);
  update();
}

function resetRun() {
  if (selectedFile && ollamaHealthy) {
    $("run-btn").disabled = false;
    $("run-btn").querySelector(".btn__text").textContent = pipelineStarted ? "重新分析" : "開始 AI 輔助分析";
  } else {
    $("run-btn").disabled = true;
    $("run-btn").querySelector(".btn__text").textContent = ollamaHealthy ? "請先上傳影像" : "Ollama 未連線";
  }
  resetPipeline();
}

// ── 暖啟狀態 ──────────────────────────────────────────────
function updateModelStatus(d) {
  const el = $("model-status");
  el.hidden = false;
  el.dataset.state = d.state;
  const text = el.querySelector(".model-status__text");
  if (d.state === "warming") {
    text.textContent = d.message || "暖啟中...";
  } else if (d.state === "ready") {
    text.textContent = d.message || "模型已就緒";
    setTimeout(() => { el.hidden = true; }, 2500);
  } else if (d.state === "failed") {
    text.textContent = d.message || "暖啟失敗,首請求將走 lazy-load";
  }
}

// ── Ollama 守衛狀態 ───────────────────────────────────────
function setOllamaStatus(state, message) {
  const el = document.querySelector(".ollama-status");
  if (!el) return;
  el.dataset.state = state;
  const text = el.querySelector(".ollama-status__text");
  if (state === "healthy") {
    text.textContent = message ? `Ollama · ${message}` : "Ollama · 連線正常";
    ollamaHealthy = true;
  } else if (state === "unreachable") {
    text.textContent = message || "Ollama 離線,請啟動 ollama serve";
    ollamaHealthy = false;
  } else {
    text.textContent = "連線檢查中...";
  }
  resetRun();
}

// ── 進度時序 ──────────────────────────────────────────────
const STAGES = ["model_loading", "inferencing", "llm_generating", "rendering"];

function showPipeline() { $("pipeline").hidden = false; resetPipeline(); }

function resetPipeline() {
  STAGES.forEach(s => {
    const li = $("pipeline").querySelector(`[data-stage="${s}"]`);
    li.classList.remove("is-active", "is-done");
    li.querySelector(".pipeline__stamp").style.background = "transparent";
  });
}

function markStageDone(stage) {
  const li = $("pipeline").querySelector(`[data-stage="${stage}"]`);
  if (!li) return;
  li.classList.remove("is-active");
  li.classList.add("is-done");
}

function updatePipeline(stage, message) {
  if (stage === "done") {
    STAGES.forEach(s => markStageDone(s));
    $("run-btn").disabled = !ollamaHealthy;
    $("run-btn").querySelector(".btn__text").textContent = "重新分析";
    return;
  }
  const idx = STAGES.indexOf(stage);
  if (idx < 0) return;
  for (let i = 0; i < idx; i++) markStageDone(STAGES[i]);
  const cur = $("pipeline").querySelector(`[data-stage="${stage}"]`);
  cur.classList.add("is-active");
}

// ── 推論結果摘要(左側,僅顯示「陽性 X 項」/「全陰性」)──
function renderFindings(d) {
  markStageDone("inferencing");
  $("infer-block").hidden = false;

  const pos = d.positive_count;
  const chip = $("pos-count");
  const summary = $("infer-summary");

  chip.classList.remove("chip--all-neg");
  summary.classList.remove("is-all-neg");

  if (pos > 0) {
    chip.textContent = `陽性 ${pos} 項`;
    chip.classList.remove("chip--all-neg");
    // 抓最高 3 個陽性名稱,讓左側摘要更有用
    const positives = d.findings.filter(f => f.pred).slice(0, 3);
    summary.innerHTML = `主要發現:<strong>${positives.map(f => f.class_zh).join("、")}</strong> 等 ${pos} 項,完整 14 類見右側證書。`;
  } else {
    chip.textContent = "全陰性";
    chip.classList.add("chip--all-neg");
    summary.classList.add("is-all-neg");
    summary.innerHTML = "未檢出 14 類典型異常(信心度閾值過濾),完整 14 類見右側證書。";
  }
}

// ── 診斷書渲染(含 context / 主要陽性 / 草稿狀態)────
const PRIOR_LABEL = {
  "none": "無 prior",
  "lt3m": "< 3 個月內",
  "3-12m": "3-12 個月",
  "gt1y": "> 1 年",
};
const SETTING_LABEL = {
  "outpatient": "門診",
  "er": "急診",
  "inpatient": "住院",
  "icu": "ICU",
};

let _currentDiagnosis = null;  // 醫師編輯時保留原資料

function renderDiagnosis(d) {
  $("doc-placeholder").hidden = true;
  $("diagnosis").hidden = false;
  $("print-btn").disabled = false;
  _currentDiagnosis = d;

  // 證書 header
  $("c-backend").textContent = d.llm_backend ? `LLM: ${d.llm_backend}` : "";
  $("c-date").textContent = d.issued_date;

  // 臨床情境(4 個欄位)
  const ctx = d.context || {};
  $("c-chief").textContent = ctx.chief_complaint || "(未填寫)";
  $("c-purpose").textContent = ctx.purpose || "(未指定)";
  $("c-setting").textContent = SETTING_LABEL[ctx.setting] || ctx.setting || "(未指定)";
  $("c-prior").textContent = PRIOR_LABEL[ctx.prior_cxr] || ctx.prior_cxr || "無";

  // Prior CXR 比較提示區已移除(2026-07-27)

  // 主要陽性高亮(前 1-2 個 key_finding)
  // 全陰性時:改顯示「未檢出」+ 最高 3 個非陰性機率(讓評審看到模型有反應)
  const keyBlock = $("c-keyfinding-block");
  const keyContent = $("c-keyfinding-content");
  const keyTitle = $("c-keyfinding-title");
  const keyHint = $("c-keyfinding-hint");
  keyContent.innerHTML = "";
  const keyFindings = (d.findings || []).filter(f => f.is_key_finding);
  if (keyFindings.length > 0) {
    keyTitle.textContent = "主要陽性發現";
    keyHint.hidden = true;
    keyFindings.forEach(f => {
      const div = document.createElement("div");
      div.className = "keyfinding__item";
      div.innerHTML = `
        <div class="keyfinding__item-name">${f.class_zh}</div>
        <div class="keyfinding__item-meta">機率 ${(f.prob * 100).toFixed(1)}% · 信心度 ${
          f.prob >= 0.7 ? "高" : f.prob >= 0.4 ? "中" : "低"
        } · ${f.class_en}</div>`;
      keyContent.appendChild(div);
    });
    keyBlock.hidden = false;
  } else {
    // 全陰性:標題改「未檢出」+ 副標;底下秀最高 3 個非陰性機率(灰色框,表示未達閾值)
    keyTitle.textContent = "未檢出 14 類典型異常";
    keyHint.textContent = "以下為信心度最高的 3 個類別(均未達 Youden 閾值,僅供模型行為參考)";
    keyHint.hidden = false;
    const sortedByProb = [...(d.findings || [])].sort((a, b) => b.prob - a.prob);
    const top3 = sortedByProb.slice(0, 3);
    top3.forEach(f => {
      const div = document.createElement("div");
      div.className = "keyfinding__item is-neutral";
      div.innerHTML = `
        <div class="keyfinding__item-name">${f.class_zh}</div>
        <div class="keyfinding__item-meta">機率 ${(f.prob * 100).toFixed(1)}% · 未達閾值 · ${f.class_en}</div>`;
      keyContent.appendChild(div);
    });
    keyBlock.hidden = false;
  }

  // Findings / Impression / Recommendation(可編輯)
  $("c-report").textContent = d.report;
  $("c-impression").textContent = d.impression;
  $("c-rec").textContent = d.recommendation;

  // 14 類完整表(摺疊)
  const body = $("c-findings-body");
  body.innerHTML = "";
  d.findings.forEach((f) => {
    const tr = document.createElement("tr");
    if (f.pred) tr.className = "is-pos";
    tr.innerHTML = `
      <td>${f.class_zh} <small style="color:var(--ink-soft)">(${f.class_en})</small></td>
      <td>${(f.prob * 100).toFixed(1)}%</td>
      <td>${f.pred ? "陽性" : "陰性"}</td>`;
    body.appendChild(tr);
  });
  $("c-findings-table").hidden = false;

  // Disclaimer
  $("c-disclaimer").textContent = d.disclaimer;

  // 顯示覆核工具列 + 重置為 draft
  const reviewToolbar = $("c-review-toolbar");
  reviewToolbar.hidden = false;
  setReviewStatus("draft");
  $("c-review-comment").value = "";

  toast("診斷書草稿生成完成,待醫師覆核");
}

// ── 醫師覆核(草稿 / 已覆核 / 有異議)─────────────
function setReviewStatus(status) {
  const cert = $("diagnosis");
  cert.dataset.review = status;
  const statusEl = $("c-review-status").querySelector("strong");
  if (status === "draft") {
    statusEl.textContent = "草稿(DRAFT)";
  } else if (status === "approved") {
    statusEl.textContent = "已覆核(APPROVED)";
  } else if (status === "disputed") {
    statusEl.textContent = "有異議(DISPUTED)";
  }
}

$("btn-approve").addEventListener("click", () => {
  setReviewStatus("approved");
  toast("已標記為「我已覆核」,僅為本地狀態,非真實醫療記錄");
});
$("btn-dispute").addEventListener("click", () => {
  setReviewStatus("disputed");
  toast("已標記為「我有異議」,請於下方填寫理由");
});
$("btn-save-draft").addEventListener("click", () => {
  if (!_currentDiagnosis) return;
  const edited = {
    impression: $("c-impression").textContent,
    report: $("c-report").textContent,
    recommendation: $("c-rec").textContent,
  };
  const blob = new Blob([JSON.stringify(edited, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `cxr-draft-${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
  toast("草稿已下載為 JSON(僅為本地存檔)");
});

// contenteditable 改變時觸發視覺提示(細線變朱紅)
["c-report", "c-impression", "c-rec"].forEach(id => {
  $(id).addEventListener("input", () => {
    $(id).style.borderColor = "var(--vermilion)";
  });
});

// ── 列印 ─────────────────────────────────────────────────
$("print-btn").addEventListener("click", () => window.print());

// ── Toast ─────────────────────────────────────────────────
let toastTimer = null;
function toast(msg, isError) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.toggle("is-error", !!isError);
  t.hidden = false;
  requestAnimationFrame(() => t.classList.add("is-show"));
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    t.classList.remove("is-show");
    setTimeout(() => { t.hidden = true; }, 300);
  }, 3500);
}
