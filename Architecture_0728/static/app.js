// ── DOM references ────────────────────────────────────────────────────────────
const chatLog = document.querySelector("[data-chat-log]");
const quickActions = document.querySelector("[data-quick-actions]");
const sessionSelect = document.querySelector("[data-session-select]");
const chatForm = document.querySelector("[data-chat-form]");
const messageInput = document.querySelector("[data-message-input]");
const submitButton = document.querySelector("[data-chat-form] button");
const connectionState = document.querySelector("[data-connection-state]");
const flowState = document.querySelector("[data-flow-state]");
const statusDot = document.querySelector("[data-status-dot]");
const stepsBody = document.getElementById("stepsBody");
const stepsTitle = document.getElementById("stepsTitle");
const stepsCounter = document.getElementById("stepsCounter");
const rawLog = document.getElementById("rawLog");
const resetButton = document.getElementById("resetButton");
const clearLogButton = document.getElementById("clearLogButton");

// ── State ─────────────────────────────────────────────────────────────────────
const PROVIDER = "openai";
let sessionId = null;
let busy = false;
let activeRow = null;
const traceStore = new WeakMap(); // message row → trace[]

// ── Logging ───────────────────────────────────────────────────────────────────
function nowStamp() {
  return new Date().toLocaleTimeString("ko-KR", { hour12: false });
}

function writeLog(label, payload, tone = "") {
  const rendered = typeof payload === "string" ? payload : JSON.stringify(payload, null, 2);
  rawLog.textContent += `[${nowStamp()}] ${label}${tone ? ` (${tone})` : ""}\n${rendered}\n\n`;
  rawLog.scrollTop = rawLog.scrollHeight;
}

function compactResponse(data) {
  if (data.session_id) {
    return {
      session_id: data.session_id,
      product_code: data.product_code,
      current_step_id: data.current_step_id,
      slots: data.slots,
      is_terminal: data.is_terminal,
    };
  }
  return {
    session: {
      session_id: data.session?.session_id,
      product_code: data.session?.product_code,
      current_step_id: data.session?.current_step_id,
      slots: data.session?.slots,
      is_terminal: data.session?.is_terminal,
    },
    response: data.response,
  };
}

function writeTrace(response) {
  const trace = response?.metadata?.trace || [];
  trace.forEach((event) => writeLog(`${PROVIDER} TRACE:${event.stage}`, event));
}

// ── Stage label & trace detail rendering ──────────────────────────────────────
function stageLabel(stage) {
  const labels = {
    NLU: "자연어 판단",
    QA_ROUTE: "Q&A 분기 판단",
    QA_INTERLUDE: "Q&A 인터럽트 감지",
    QA_REACT_PLAN: "ReACT Q&A 검색 계획",
    QA_INDEX_SEARCH: "Q&A 인덱스 후보 검색",
    QA_SOURCE_RETRIEVAL: "원본 JSON source 검색",
    QA_SOURCE_VERIFY: "검색 결과 검증",
    COMPOUND_QA_SPLIT: "복합 질의 분해",
    SUB_QA_RETRIEVAL: "질문별 근거 검색",
    COMPOUND_QA_SYNTHESIS: "복합 답변 합성",
    OPTION_SOURCE: "선택지 출처 확인",
    FLOW_DECISION: "플로우 상태 결정",
    ANSWER_GENERATION: "모델 답변 생성",
    FINAL_ANSWER: "최종 답변 구성",
  };
  return labels[stage] || stage;
}

function compactText(value, maxLength = 150) {
  const text = String(value || "").replace(/\s+/g, " ").trim();
  if (!text) return "";
  return text.length > maxLength ? `${text.slice(0, maxLength - 3)}...` : text;
}

function formatScore(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(2) : "-";
}

function addTraceLine(parent, label, value) {
  if (value === undefined || value === null || value === "" || (Array.isArray(value) && !value.length)) {
    return;
  }
  const line = document.createElement("div");
  line.className = "trace-line";
  const key = document.createElement("span");
  key.className = "trace-key";
  key.textContent = label;
  const val = document.createElement("span");
  val.className = "trace-value";
  val.textContent = Array.isArray(value) ? value.join(", ") : String(value);
  line.append(key, val);
  parent.append(line);
}

function addTraceList(parent, title, items, renderItem) {
  if (!items?.length) return;
  const wrap = document.createElement("div");
  wrap.className = "trace-subsection";
  const heading = document.createElement("div");
  heading.className = "trace-subtitle";
  heading.textContent = title;
  wrap.append(heading);
  const list = document.createElement("ol");
  list.className = "trace-mini-list";
  items.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = renderItem(item);
    list.append(li);
  });
  wrap.append(list);
  parent.append(wrap);
}

function traceDetails(event) {
  const data = event.data || {};
  const details = document.createElement("div");
  details.className = "trace-details";

  if (event.stage === "NLU") {
    addTraceLine(details, "판단", data.source || data.debug?.source);
    addTraceLine(details, "상품/섹션", [data.productHint, data.sectionHint].filter(Boolean));
    addTraceLine(details, "선택지", data.matchedOptionIndex ? `${data.matchedOptionIndex}번` : "");
    addTraceLine(details, "슬롯", Object.entries(data.slots || {}).map(([k, v]) => `${k}=${v}`));
    addTraceLine(details, "신뢰도", data.confidence);
  } else if (event.stage === "QA_INTERLUDE") {
    const matched = data.matchedQuestion || {};
    addTraceLine(details, "matched", `${matched.id || "-"} · ${matched.product || "-"} · ${matched.category || "-"} · ${matched.intent || "-"}`);
    addTraceLine(details, "question", matched.userQuestion);
    addTraceLine(details, "candidateIds", matched.candidateIds);
    addTraceLine(details, "answerSource", data.answerSource);
    addTraceLine(details, "returnStepId", data.returnStepId);
  } else if (event.stage === "QA_REACT_PLAN") {
    const plan = data.plan || {};
    addTraceLine(details, "mode", data.mode);
    addTraceLine(details, "query", plan.query);
    addTraceLine(details, "product/category/intent", [plan.product, plan.category, plan.intent].filter(Boolean).join(" / "));
    addTraceLine(details, "search_terms", plan.search_terms);
    addTraceLine(details, "selectedQuestionId", data.selectedQuestionId);
  } else if (event.stage === "QA_INDEX_SEARCH") {
    const selected = data.selected || {};
    addTraceLine(details, "selected", `${selected.id || "-"} · ${selected.product || "-"} · ${selected.category || "-"} · ${selected.intent || "-"} · score ${formatScore(selected.score)}`);
    addTraceLine(details, "question", selected.question);
    addTraceList(details, "검색 후보", (data.candidates || []).slice(0, 5), (c) => {
      const overlap = (c.overlap || []).slice(0, 6).join(", ");
      return `${c.id} · ${c.product}/${c.intent} · score ${formatScore(c.score)} · ${compactText(c.question, 70)}${overlap ? ` · overlap: ${overlap}` : ""}`;
    });
  } else if (event.stage === "QA_SOURCE_RETRIEVAL") {
    addTraceList(details, "선택된 source snippet", data.selectedSnippets || [], (s) => {
      const src = s.sourceSearch ? ` · ${s.sourceSearch}` : "";
      return `${s.productCode}/${s.stepId} · ${s.section || "-"} · score ${formatScore(s.score)}${src} · ${compactText(s.text, 110)}`;
    });
    addTraceList(details, "상품별 검색 경로", data.retrievalByProduct || [], (t) => {
      const broad = t.broadCandidates?.length ? ` · broad ${t.broadCandidates.length}건` : "";
      return `${t.productCode} · selected ${t.selectedStepId || "-"} · ${t.selectedFrom || "-"} · focused ${(t.focusedCandidates || []).length}건${broad}`;
    });
  } else if (event.stage === "QA_SOURCE_VERIFY") {
    addTraceLine(details, "selectedStepIds", data.selectedStepIds);
    addTraceLine(details, "selectedFrom", data.selectedFrom);
    addTraceList(details, "재검색/broad scan", data.rejectedOrRetried || [], (t) => {
      return `${t.productCode} · selected ${t.selectedStepId || "-"} · broad ${(t.broadCandidates || []).length}건`;
    });
  } else if (event.stage === "COMPOUND_QA_SPLIT") {
    addTraceLine(details, "원문", data.originalMessage);
    addTraceList(details, "분해 질의", data.subQueries || [], (q) => q);
    addTraceList(details, "답변된 질의", data.answeredSubQueries || [], (item) => {
      return `${item.index}. ${item.query} · ${item.product}/${item.category}/${item.intent} · ${item.matchedQuestionId}`;
    });
  } else if (event.stage === "SUB_QA_RETRIEVAL") {
    addTraceList(details, "sub-query 검색 결과", data || [], (item) => {
      const matched = item.matchedQuestion || {};
      const snippets = item.sourceSnippets || [];
      const debug = matched.matchDebug || {};
      const candidates = (debug.qaCandidates || []).slice(0, 3).map((c) => `${c.id}:${formatScore(c.score)}`).join(", ");
      const snippetSummary = snippets.slice(0, 3).map((s) => `${s.productCode}/${s.stepId}:${formatScore(s.score)}`).join(", ");
      return `${item.query} → ${matched.id || "-"} · ${matched.product || "-"} · 후보 ${candidates || "-"} · source ${snippetSummary || "-"} · snippets ${snippets.length}건`;
    });
  } else if (event.stage === "COMPOUND_QA_SYNTHESIS") {
    addTraceLine(details, "합성 답변", compactText(data.message, 220));
  } else if (event.stage === "FLOW_DECISION") {
    addTraceLine(details, "phase", data.phase);
    addTraceLine(details, "from → to", [data.previousStepId || data.currentStepId, data.matchedNextStepId || data.nextStepId].filter(Boolean).join(" → "));
    addTraceLine(details, "autoSkipped", (data.autoSkippedSteps || []).map((s) => s.stepId || s));
    addTraceLine(details, "slots", Object.entries(data.slotStore || {}).map(([k, v]) => `${k}=${v}`));
  } else if (event.stage === "OPTION_SOURCE") {
    addTraceLine(details, "step", `${data.productCode || "-"} / ${data.stepId || "-"} / ${data.section || "-"}`);
    addTraceLine(details, "userAction", data.userActionType);
    addTraceLine(details, "options", data.optionLabels);
    addTraceLine(details, "sourcePath", data.sourcePath);
  } else if (event.stage === "ANSWER_GENERATION") {
    addTraceLine(details, "answerSource", data.source);
    addTraceLine(details, "error", data.error);
    addTraceLine(details, "sourceBotMessage", compactText(data.sourceBotMessage, 220));
  } else if (event.stage === "FINAL_ANSWER") {
    addTraceLine(details, "finalStep", `${data.productCode || "-"} / ${data.stepId || "-"} / ${data.section || "-"}`);
    addTraceLine(details, "options", (data.options || []).map((opt, i) => `${i + 1}. ${opt.label}`));
    addTraceLine(details, "terminal", data.isTerminal);
  } else {
    addTraceLine(details, "summary", compactText(JSON.stringify(data), 260));
  }

  return details;
}

function renderActualTrace(list, trace) {
  list.replaceChildren();
  if (!trace.length) {
    const item = document.createElement("li");
    item.className = "progress-step done";
    const marker = document.createElement("span");
    marker.className = "progress-marker";
    const copy = document.createElement("span");
    copy.className = "progress-copy";
    const label = document.createElement("strong");
    label.textContent = "서버 trace 없음";
    const detail = document.createElement("small");
    detail.textContent = "응답은 완료됐지만 단계별 metadata가 포함되지 않았습니다.";
    copy.append(label, detail);
    item.append(marker, copy);
    list.append(item);
    return;
  }
  trace.forEach((event, index) => {
    const item = document.createElement("li");
    item.className = "progress-step trace-step done";
    const marker = document.createElement("span");
    marker.className = "progress-marker";
    const copy = document.createElement("span");
    copy.className = "progress-copy";
    const label = document.createElement("strong");
    label.textContent = `${index + 1}. ${stageLabel(event.stage)}`;
    const detail = document.createElement("small");
    detail.textContent = event.summary || event.stage;
    copy.append(label, detail, traceDetails(event));
    item.append(marker, copy);
    list.append(item);
  });
}

// ── Steps panel ───────────────────────────────────────────────────────────────
function showStepsTrace(row, trace) {
  if (activeRow) activeRow.classList.remove("active-message");
  activeRow = row;
  if (row) row.classList.add("active-message");

  stepsBody.replaceChildren();

  if (!trace?.length) {
    const p = document.createElement("p");
    p.className = "steps-placeholder";
    p.textContent = "이 메시지의 실행 단계 정보가 없습니다.";
    stepsBody.append(p);
    stepsTitle.textContent = "실행 단계";
    stepsCounter.textContent = "";
    return;
  }

  const list = document.createElement("ol");
  list.className = "progress-list";
  stepsBody.append(list);
  renderActualTrace(list, trace);
  stepsTitle.textContent = `실행 단계 ${trace.length}개`;
  stepsCounter.textContent = `${trace.length}/${trace.length}`;
  stepsBody.scrollTop = 0;
}

function showStepsLoading() {
  stepsBody.replaceChildren();
  const p = document.createElement("p");
  p.className = "steps-placeholder";
  p.textContent = "처리 중...";
  stepsBody.append(p);
  stepsTitle.textContent = "실행 단계";
  stepsCounter.textContent = "running";
}

function resetStepsPanel() {
  stepsBody.replaceChildren();
  const p = document.createElement("p");
  p.className = "steps-placeholder";
  p.innerHTML = "대화 메시지를 클릭하면<br>실행 단계가 표시됩니다.";
  stepsBody.append(p);
  stepsTitle.textContent = "실행 단계";
  stepsCounter.textContent = "";
}

// ── Chat rendering ────────────────────────────────────────────────────────────
// ── Markdown 렌더링 (경량, 외부 의존성 없음) ──────────────────────────────────
function renderMarkdown(src) {
  const escape = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const inline = (t) =>
    escape(t)
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

  const lines = String(src).split(/\r?\n/);
  const isTableRow = (l) => /^\s*\|.*\|\s*$/.test(l);
  const isTableSep = (l) =>
    /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(l);
  const splitCells = (l) =>
    l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());

  let html = "";
  let listType = null; // "ul" | "ol"
  const closeList = () => {
    if (listType) {
      html += `</${listType}>`;
      listType = null;
    }
  };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) {
      closeList();
      continue;
    }

    // GFM 표: 헤더 행 다음에 구분선(|---|---|)이 오면 <table>로 렌더
    if (isTableRow(lines[i]) && i + 1 < lines.length && isTableSep(lines[i + 1])) {
      closeList();
      const header = splitCells(lines[i]);
      i += 2;
      let rows = "";
      while (i < lines.length && isTableRow(lines[i])) {
        const cells = splitCells(lines[i]);
        rows += "<tr>" + cells.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>";
        i++;
      }
      i--; // for 루프의 i++ 보정
      const head = header.map((h) => `<th>${inline(h)}</th>`).join("");
      html += `<table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table>`;
      continue;
    }

    let m;
    if ((m = line.match(/^[-*]\s+(.*)$/))) {
      if (listType !== "ul") {
        closeList();
        html += "<ul>";
        listType = "ul";
      }
      html += `<li>${inline(m[1])}</li>`;
    } else if ((m = line.match(/^\d+\.\s+(.*)$/))) {
      if (listType !== "ol") {
        closeList();
        html += "<ol>";
        listType = "ol";
      }
      html += `<li>${inline(m[1])}</li>`;
    } else {
      closeList();
      html += `<p>${inline(line)}</p>`;
    }
  }
  closeList();
  return html;
}

function appendMessage(role, content, metadata = {}, trace = []) {
  const row = document.createElement("article");
  row.className = `message-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (role === "assistant" && metadata.productCode) {
    const meta = document.createElement("div");
    meta.className = "meta-line";
    const nlu = metadata.nluSource ? ` · ${metadata.nluSource}` : "";
    const answer = metadata.answerSource ? ` · answer:${metadata.answerSource}` : "";
    meta.textContent = `${metadata.modelProvider || PROVIDER} · ${metadata.productCode} · ${metadata.section || "-"} · ${metadata.stepId || "-"}${nlu}${answer}`;
    bubble.append(meta);
  }

  const text = document.createElement("div");
  if (role === "assistant" && content) {
    text.className = "md";
    text.innerHTML = renderMarkdown(content);
  } else {
    text.textContent = content;
  }
  bubble.append(text);
  row.append(bubble);
  chatLog.append(row);
  chatLog.scrollTop = chatLog.scrollHeight;

  if (role === "assistant") {
    traceStore.set(row, trace);
    row.addEventListener("click", () => showStepsTrace(row, traceStore.get(row)));
  }

  return { row, bubble, text };
}

function appendLoadingBubble() {
  const row = document.createElement("article");
  row.className = "message-row assistant";
  const bubble = document.createElement("div");
  bubble.className = "bubble loading-bubble";
  bubble.textContent = "처리 중";
  row.append(bubble);
  chatLog.append(row);
  chatLog.scrollTop = chatLog.scrollHeight;
  return row;
}

async function appendStreamingAssistant(content, metadata = {}, trace = []) {
  const { row, text } = appendMessage("assistant", "", metadata, trace);
  text.classList.add("stream-cursor");
  const chunks = content.match(/.{1,3}/gs) || [content];
  let accumulated = "";
  for (const chunk of chunks) {
    accumulated += chunk;
    text.textContent = accumulated;
    chatLog.scrollTop = chatLog.scrollHeight;
    await new Promise((resolve) => setTimeout(resolve, 14));
  }
  text.classList.remove("stream-cursor");
  text.className = "md";
  text.innerHTML = renderMarkdown(content);
  chatLog.scrollTop = chatLog.scrollHeight;
  return row;
}

// ── Options ───────────────────────────────────────────────────────────────────
function renderOptions(options = []) {
  quickActions.replaceChildren();
  options.forEach((option, index) => {
    const button = document.createElement("button");
    button.className = "choice-button";
    button.type = "button";
    button.textContent = `${index + 1}. ${option.label}`;
    button.addEventListener("click", () => sendMessage(String(index + 1), option.label));
    quickActions.append(button);
  });
}

// ── Status ────────────────────────────────────────────────────────────────────
function setStatus(state, flowText = null) {
  statusDot.className = `status-dot ${state}`;
  connectionState.textContent =
    state === "busy" ? "응답 생성 중" : state === "error" ? "오류" : "연결됨";
  if (flowText !== null) flowState.textContent = flowText;
}

function setBusy(nextBusy) {
  busy = nextBusy;
  messageInput.disabled = nextBusy;
  submitButton.disabled = nextBusy;
  for (const button of quickActions.querySelectorAll("button")) {
    button.disabled = nextBusy;
  }
}

// ── Session list ──────────────────────────────────────────────────────────────
async function refreshSessionList() {
  try {
    const data = await requestJson(`/sessions?modelProvider=${encodeURIComponent(PROVIDER)}`);
    sessionSelect.replaceChildren();
    const empty = document.createElement("option");
    empty.value = "";
    empty.textContent = "저장 세션 선택";
    sessionSelect.append(empty);
    for (const item of data.sessions || []) {
      const option = document.createElement("option");
      option.value = item.sessionId;
      const last = (item.lastUserMessage || item.lastAssistantMessage || "대화 없음").slice(0, 34);
      const terminal = item.isTerminal ? "종료" : "진행";
      option.textContent = `${item.productCode}/${item.currentStepId || "-"} · ${terminal} · ${last}`;
      sessionSelect.append(option);
    }
    sessionSelect.value = sessionId || "";
  } catch (error) {
    writeLog("SESSION_LIST_ERROR", { message: error.message }, "error");
  }
}

// ── API ───────────────────────────────────────────────────────────────────────
async function requestJson(url, options = {}) {
  const requestBody = options.body ? JSON.parse(options.body) : null;
  writeLog(`${PROVIDER} REQUEST`, { method: options.method || "GET", url, body: requestBody });
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await response.json();
  writeLog(`${PROVIDER} RESPONSE`, compactResponse(data), response.ok ? "" : "error");
  if (!response.ok) {
    const message = data.error?.message || "요청을 처리하지 못했습니다.";
    throw new Error(message);
  }
  return data;
}

// ── Send message ──────────────────────────────────────────────────────────────
async function sendMessage(message, displayMessage) {
  const normalized = message.trim();
  if (!normalized || busy) return;

  setBusy(true);
  setStatus("busy", "처리 중");
  appendMessage("user", displayMessage || normalized);
  messageInput.value = "";

  const loadingRow = appendLoadingBubble();
  showStepsLoading();

  try {
    const data = sessionId
      ? await requestJson(`/sessions/${sessionId}/messages`, {
          method: "POST",
          body: JSON.stringify({ message: normalized }),
        })
      : await requestJson("/sessions", {
          method: "POST",
          body: JSON.stringify({ message: normalized, modelProvider: PROVIDER }),
        });

    sessionId = data.session.session_id;
    const trace = data.response?.metadata?.trace || [];

    chatLog.removeChild(loadingRow);
    writeTrace(data.response);

    const newRow = await appendStreamingAssistant(data.response.message, data.response.metadata, trace);
    showStepsTrace(newRow, trace);
    renderOptions(data.response.options || []);
    flowState.textContent = `${data.response.productCode} / ${data.response.stepId}`;
    await refreshSessionList();
    setStatus("ready");
  } catch (error) {
    if (chatLog.contains(loadingRow)) chatLog.removeChild(loadingRow);
    appendMessage("error", error.message);
    quickActions.replaceChildren();
    setStatus("error", "오류");
    writeLog(`${PROVIDER} ERROR`, { message: error.message }, "error");
    resetStepsPanel();
  } finally {
    setBusy(false);
    messageInput.focus();
  }
}

// ── Load session ──────────────────────────────────────────────────────────────
function finalTraceData(metadata = {}) {
  const trace = metadata.trace || [];
  const final = [...trace].reverse().find((event) => event.stage === "FINAL_ANSWER");
  return final?.data || {};
}

async function loadSession(id) {
  if (!id || busy) return;
  setBusy(true);
  setStatus("busy", "세션 불러오는 중");
  try {
    const data = await requestJson(`/sessions/${id}`);
    const session = data.session || data;
    sessionId = session.session_id;
    chatLog.replaceChildren();
    activeRow = null;

    for (const turn of session.history || []) {
      const trace = turn.metadata?.trace || [];
      appendMessage(turn.role, turn.content, turn.metadata || {}, trace);
    }

    const lastAssistant = [...(session.history || [])].reverse().find((t) => t.role === "assistant");
    renderOptions(finalTraceData(lastAssistant?.metadata || {}).options || []);

    flowState.textContent = session.current_step_id
      ? `${session.product_code} / ${session.current_step_id}`
      : "상담 시작 전";

    const assistantRows = [...chatLog.querySelectorAll(".message-row.assistant")];
    const lastRow = assistantRows[assistantRows.length - 1];
    if (lastRow) {
      showStepsTrace(lastRow, traceStore.get(lastRow) || []);
    } else {
      resetStepsPanel();
    }

    setStatus("ready");
    writeLog(`${PROVIDER} SESSION_LOADED`, {
      sessionId: session.session_id,
      currentStepId: session.current_step_id,
      turns: session.history?.length || 0,
    });
  } catch (error) {
    appendMessage("error", error.message);
    setStatus("error", "오류");
  } finally {
    setBusy(false);
    messageInput.focus();
  }
}

// ── Reset ─────────────────────────────────────────────────────────────────────
function resetAll() {
  sessionId = null;
  activeRow = null;
  chatLog.replaceChildren();
  quickActions.replaceChildren();
  resetStepsPanel();
  flowState.textContent = "상담 시작 전";
  setStatus("ready");
  appendMessage("assistant", "전세대출 상담을 시작해보세요.");
  writeLog("SESSION_RESET", { provider: PROVIDER });
  refreshSessionList();
  messageInput.focus();
}

// ── Event listeners ───────────────────────────────────────────────────────────
chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(messageInput.value, messageInput.value);
});

sessionSelect.addEventListener("change", () => {
  loadSession(sessionSelect.value);
});

resetButton.addEventListener("click", resetAll);

clearLogButton.addEventListener("click", () => {
  rawLog.textContent = "";
  writeLog("LOG", "cleared");
});

// ── Init ──────────────────────────────────────────────────────────────────────
resetAll();
refreshSessionList();
writeLog("BOOT", { provider: PROVIDER, model: "gpt-4o-mini" });
