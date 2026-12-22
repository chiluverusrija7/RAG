(() => {
  "use strict";

  const STORAGE_KEY = "klh_mvp_chat_v1";
  let officialQuestions = [];
  let conversation = loadConversation();
  let currentPdfPage = 1;
  let isBusy = false;

  const statusPill = document.getElementById("statusPill");
  const statusText = document.getElementById("statusText");
  const configBanner = document.getElementById("configBanner");
  const contentScroll = document.getElementById("contentScroll");
  const heroSection = document.getElementById("heroSection");
  const filterInput = document.getElementById("filterInput");
  const clearFilterBtn = document.getElementById("clearFilterBtn");
  const questionsSection = document.getElementById("questionsSection");
  const questionCount = document.getElementById("questionCount");
  const questionsGrid = document.getElementById("questionsGrid");
  const noFilterMatch = document.getElementById("noFilterMatch");
  const conversationSection = document.getElementById("conversationSection");
  const showQuestionsBtn = document.getElementById("showQuestionsBtn");
  const messagesList = document.getElementById("messagesList");
  const chatForm = document.getElementById("chatForm");
  const questionInput = document.getElementById("questionInput");
  const sendBtn = document.getElementById("sendBtn");
  const clearBtn = document.getElementById("clearBtn");
  const inspectorToggle = document.getElementById("inspectorToggle");
  const evidenceDrawer = document.getElementById("evidenceDrawer");
  const closeDrawerBtn = document.getElementById("closeDrawerBtn");
  const tabEvidence = document.getElementById("tabEvidence");
  const tabInspector = document.getElementById("tabInspector");
  const evidencePanel = document.getElementById("evidencePanel");
  const inspectorPanel = document.getElementById("inspectorPanel");
  const evidenceEmpty = document.getElementById("evidenceEmpty");
  const evidenceContent = document.getElementById("evidenceContent");
  const evChunkType = document.getElementById("evChunkType");
  const evPageLabel = document.getElementById("evPageLabel");
  const evBreadcrumb = document.getElementById("evBreadcrumb");
  const evQuoteBox = document.getElementById("evQuoteBox");
  const evQuoteText = document.getElementById("evQuoteText");
  const evFullText = document.getElementById("evFullText");
  const evPageImg = document.getElementById("evPageImg");
  const prevPageBtn = document.getElementById("prevPageBtn");
  const nextPageBtn = document.getElementById("nextPageBtn");
  const pageNavLabel = document.getElementById("pageNavLabel");
  const openPageLink = document.getElementById("openPageLink");
  const inspectorEmpty = document.getElementById("inspectorEmpty");
  const inspectorContent = document.getElementById("inspectorContent");
  const auditBtn = document.getElementById("auditBtn");
  const auditDialog = document.getElementById("auditDialog");
  const closeAuditBtn = document.getElementById("closeAuditBtn");
  const auditBody = document.getElementById("auditBody");

  function loadConversation() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch { return []; }
  }

  function saveConversation() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(conversation.slice(-40))); } catch { /* ignore */ }
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdown(md) {
    const safe = escapeHtml(md || "");
    const lines = safe.split(/\r?\n/);
    const out = [];
    let inUl = false, inOl = false, tableRows = [];
    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };
    const flushTable = () => {
      if (!tableRows.length) return;
      const body = tableRows.filter(r => !/^\|[\s\-:|]+\|$/.test(r.trim()));
      if (body.length) {
        out.push("<table>");
        body.forEach((row, i) => {
          const cells = row.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
          const tag = i === 0 ? "th" : "td";
          out.push("<tr>" + cells.map(c => `<${tag}>${inlineMd(c)}</${tag}>`).join("") + "</tr>");
        });
        out.push("</table>");
      }
      tableRows = [];
    };
    const inlineMd = (t) => t
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

    for (const raw of lines) {
      const line = raw.trim();
      if (/^\|.*\|$/.test(line)) { closeLists(); tableRows.push(line); continue; }
      else flushTable();
      if (!line) { closeLists(); continue; }
      if (/^#{1,4}\s+/.test(line)) { closeLists(); out.push(`<h4>${inlineMd(line.replace(/^#{1,4}\s+/, ""))}</h4>`); }
      else if (/^[-•*]\s+/.test(line)) { if (inOl) { out.push("</ol>"); inOl = false; } if (!inUl) { out.push("<ul>"); inUl = true; } out.push(`<li>${inlineMd(line.replace(/^[-•*]\s+/, ""))}</li>`); }
      else if (/^\d+\.\s+/.test(line)) { if (inUl) { out.push("</ul>"); inUl = false; } if (!inOl) { out.push("<ol>"); inOl = true; } out.push(`<li>${inlineMd(line.replace(/^\d+\.\s+/, ""))}</li>`); }
      else { closeLists(); out.push(`<p>${inlineMd(line)}</p>`); }
    }
    closeLists(); flushTable();
    return out.join("");
  }

  function renderOfficialCards(filterTerm = "") {
    const term = filterTerm.trim().toLowerCase();
    clearFilterBtn.classList.toggle("hidden", !term);
    const filtered = officialQuestions.filter(item =>
      !term || item.question.toLowerCase().includes(term) || item.category.toLowerCase().includes(term)
    );
    questionCount.textContent = `Showing ${filtered.length} of ${officialQuestions.length}`;
    noFilterMatch.classList.toggle("hidden", filtered.length > 0);
    questionsGrid.innerHTML = "";
    filtered.forEach(item => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "q-card";
      btn.innerHTML = `
        <div class="q-card-top">
          <span class="q-num">Q${item.id}</span>
          <span class="q-cat">${escapeHtml(item.category)}</span>
        </div>
        <div class="q-text">${escapeHtml(item.question)}</div>`;
      btn.addEventListener("click", () => askQuestion(item.question));
      questionsGrid.appendChild(btn);
    });
  }

  function openDrawer(tab = "evidence") {
    evidenceDrawer.classList.add("open");
    inspectorToggle.setAttribute("aria-pressed", "true");
    switchTab(tab);
  }
  function closeDrawer() {
    evidenceDrawer.classList.remove("open");
    inspectorToggle.setAttribute("aria-pressed", "false");
  }
  function switchTab(tab) {
    const isEv = tab === "evidence";
    tabEvidence.classList.toggle("active", isEv);
    tabEvidence.setAttribute("aria-selected", String(isEv));
    tabInspector.classList.toggle("active", !isEv);
    tabInspector.setAttribute("aria-selected", String(!isEv));
    evidencePanel.classList.toggle("hidden", !isEv);
    inspectorPanel.classList.toggle("hidden", isEv);
  }

  function setPagePreview(pdfPage) {
    const p = Math.max(1, Math.min(28, Number(pdfPage) || 1));
    currentPdfPage = p;
    pageNavLabel.textContent = `PDF ${p} / p.${p + 1}`;
    evPageImg.alt = `KLH regulations PDF page ${p} (Printed p. ${p + 1})`;
    evPageImg.onerror = () => {
      evPageImg.alt = "Page preview unavailable — supply KLH_Document.pdf locally and rebuild page images to enable PNG previews.";
    };
    evPageImg.src = `/api/pages/${p}`;
    openPageLink.href = `/api/pages/${p}`;
    prevPageBtn.disabled = p <= 1;
    nextPageBtn.disabled = p >= 28;
  }

  function showCitation(cit) {
    evidenceEmpty.classList.add("hidden");
    evidenceContent.classList.remove("hidden");
    evChunkType.textContent = cit.chunk_type || "prose";
    evPageLabel.textContent = cit.page_range_label || "";
    evBreadcrumb.textContent = cit.breadcrumb || cit.section || "KLH Regulations";
    if (cit.quote) { evQuoteBox.classList.remove("hidden"); evQuoteText.textContent = cit.quote; }
    else { evQuoteBox.classList.add("hidden"); }
    evFullText.textContent = cit.text || cit.excerpt || "";
    setPagePreview(cit.primary_pdf_page || 1);
    openDrawer("evidence");
  }

  function renderInspector(resp) {
    if (!resp) {
      inspectorEmpty.classList.remove("hidden");
      inspectorContent.classList.add("hidden");
      return;
    }
    inspectorEmpty.classList.add("hidden");
    inspectorContent.classList.remove("hidden");
    const dbg = resp.retrieval_debug || {};
    const cands = resp.retrieved_candidates || [];
    const stats = `
      <div class="insp-summary">
        <div class="insp-stat"><div class="k">Mode</div><div class="v">${escapeHtml(resp.mode || "—")}</div></div>
        <div class="insp-stat"><div class="k">Latency</div><div class="v">${resp.latency_ms ?? 0} ms</div></div>
        <div class="insp-stat"><div class="k">Top BM25 Score</div><div class="v">${dbg.top_bm25_score ?? "—"}</div></div>
        <div class="insp-stat"><div class="k">Gate</div><div class="v">${escapeHtml(resp.gate_reason || "—")}</div></div>
      </div>`;
    const cards = cands.map((c, i) => `
      <div class="insp-card" data-idx="${i}">
        <div class="insp-card-head">
          <span>${escapeHtml(c.breadcrumb)}</span>
          <span style="white-space:nowrap">${escapeHtml(c.page_range_label)}</span>
        </div>
        <div class="insp-scores">
          <span>ID: ${escapeHtml(c.chunk_id)}</span>
          <span>BM25 #${c.bm25_rank ?? "—"} (${c.bm25_score})</span>
        </div>
        <div class="insp-excerpt">${escapeHtml(c.excerpt)}</div>
      </div>`).join("");
    inspectorContent.innerHTML = stats + `<div class="ev-label">Retrieved Chunks (${cands.length})</div>` + cards;
    inspectorContent.querySelectorAll(".insp-card").forEach(el => {
      el.addEventListener("click", () => {
        const c = cands[Number(el.dataset.idx)];
        if (c) showCitation({ ...c, text: c.excerpt, quote: "" });
      });
    });
  }

  function appendMessage(entry) {
    conversationSection.classList.remove("hidden");
    const wrap = document.createElement("article");
    wrap.className = `msg msg-${entry.role}`;

    if (entry.role === "user") {
      wrap.innerHTML = `<div class="bubble bubble-user">${escapeHtml(entry.content)}</div>`;
      messagesList.appendChild(wrap);
      return;
    }
    if (entry.isError) {
      wrap.innerHTML = `
        <div class="bubble bubble-assistant bubble-error">
          <div class="assistant-head"><span>Error</span></div>
          <div>${escapeHtml(entry.content)}</div>
        </div>`;
      messagesList.appendChild(wrap);
      return;
    }

    const resp = entry.meta || {};
    const mode = resp.mode || "groq-live";
    let badge = `<span class="badge badge-groq">Groq Live &middot; ${escapeHtml(resp.model_used || "")}</span>`;
    let extraClass = "";
    if (resp.abstained) {
      badge = `<span class="badge badge-abstain">Not in regulations</span>`;
      extraClass = "bubble-abstained";
    } else if (mode === "bm25-extractive-fallback") {
      badge = `<span class="badge badge-fallback">BM25 Extractive Fallback</span>`;
      extraClass = "bubble-fallback";
    }

    const noticeHtml = resp.notice && !resp.abstained
      ? `<div class="notice-bar">${escapeHtml(resp.notice)}</div>` : "";
    const corrHtml = resp.history_correction
      ? `<div class="callout"><strong>Correction from Regulations:</strong> ${escapeHtml(resp.history_correction)}</div>` : "";
    const confHtml = resp.conflicts_noted
      ? `<div class="callout"><strong>Source Wording Note:</strong> ${escapeHtml(resp.conflicts_noted)}</div>` : "";

    const cits = resp.citations || [];
    const citHtml = cits.length ? `
      <div class="citations-wrap">
        <div class="citations-label">Supporting PDF Sources (${cits.length})</div>
        <div class="citations-list">
          ${cits.map((c, i) => `
            <button class="citation-chip" type="button" data-cit-idx="${i}">
              <span class="cit-num">${i + 1}</span>
              <span>${escapeHtml(c.section)} &middot; ${escapeHtml(c.page_range_label)}</span>
            </button>`).join("")}
        </div>
      </div>` : "";

    wrap.innerHTML = `
      <div class="bubble bubble-assistant ${extraClass}">
        <div class="assistant-head">
          <span>Assistant</span>
          ${badge}
          ${resp.latency_ms ? `<span class="badge-meta">${resp.latency_ms} ms</span>` : ""}
        </div>
        ${noticeHtml}
        <div class="md-body">${renderMarkdown(entry.content)}</div>
        ${corrHtml}
        ${confHtml}
        ${citHtml}
      </div>`;

    wrap.querySelectorAll(".citation-chip").forEach(btn => {
      btn.addEventListener("click", () => {
        const c = cits[Number(btn.dataset.citIdx)];
        if (c) showCitation(c);
      });
    });
    messagesList.appendChild(wrap);
  }

  function showLoading() {
    conversationSection.classList.remove("hidden");
    const el = document.createElement("article");
    el.className = "msg msg-assistant";
    el.id = "loadingBubble";
    el.innerHTML = `
      <div class="bubble bubble-assistant">
        <div class="assistant-head"><span>Retrieving KLH regulations&hellip;</span></div>
        <div class="typing-dots"><span></span><span></span><span></span></div>
      </div>`;
    messagesList.appendChild(el);
    el.scrollIntoView({ behavior: "smooth", block: "end" });
    return el;
  }

  function renderConversation() {
    messagesList.innerHTML = "";
    if (!conversation.length) {
      conversationSection.classList.add("hidden");
      return;
    }
    conversation.forEach(m => appendMessage(m));
    const last = [...conversation].reverse().find(m => m.role === "assistant" && m.meta);
    if (last) renderInspector(last.meta);
  }

  async function askQuestion(text) {
    const q = String(text || "").trim();
    if (!q || isBusy) return;
    isBusy = true;
    sendBtn.disabled = true;
    questionInput.value = "";
    questionInput.style.height = "auto";

    const history = conversation
      .filter(m => !m.isError)
      .slice(-8)
      .map(m => ({ role: m.role, content: String(m.content || "").slice(0, 1500) }));

    const userEntry = { role: "user", content: q };
    conversation.push(userEntry);
    appendMessage(userEntry);
    const loader = showLoading();

    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, history, include_debug: true }),
      });
      loader.remove();
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        let msg = `Request failed (${res.status})`;
        if (typeof data.detail === "string") {
          msg = data.detail;
        } else if (Array.isArray(data.detail)) {
          msg = data.detail.map(e => e?.msg || JSON.stringify(e)).join("; ");
        } else if (data.detail) {
          msg = JSON.stringify(data.detail);
        }
        const err = { role: "assistant", content: msg, isError: true };
        conversation.push(err);
        appendMessage(err);
      } else {
        const asst = { role: "assistant", content: data.answer, meta: data };
        conversation.push(asst);
        appendMessage(asst);
        renderInspector(data);
        saveConversation();
        // Refresh health badge in case user just added .env key
        loadHealth();
      }
    } catch {
      loader.remove();
      const err = { role: "assistant", content: "Backend server unreachable. Verify FastAPI is running on port 8000.", isError: true };
      conversation.push(err);
      appendMessage(err);
    } finally {
      isBusy = false;
      sendBtn.disabled = false;
      contentScroll.scrollTop = contentScroll.scrollHeight;
    }
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const h = await res.json();
      if (!h.index_ready) {
        statusPill.className = "status-pill status-err";
        statusText.textContent = "Index missing";
        configBanner.textContent = "Retrieval index not loaded. Run `python -m src.ingest.build_index --no-vectors`.";
        configBanner.classList.remove("hidden");
      } else if (!h.groq_configured) {
        statusPill.className = "status-pill status-warn";
        statusText.textContent = `${h.chunks_indexed} chunks · Fallback mode`;
        configBanner.textContent = "BM25 retrieval is live. To enable synthesized Groq LLM answers, paste your key into GROQ_API_KEY in E:\\RAG\\.env — no restart needed.";
        configBanner.classList.remove("hidden");
      } else {
        statusPill.className = "status-pill status-ok";
        statusText.textContent = `${h.chunks_indexed} chunks · Groq Live`;
        configBanner.classList.add("hidden");
      }
    } catch {
      statusPill.className = "status-pill status-err";
      statusText.textContent = "API offline";
    }
  }

  async function loadOfficialQuestions() {
    try {
      const res = await fetch("/api/official-questions");
      const data = await res.json();
      officialQuestions = data.questions || [];
      renderOfficialCards(filterInput.value);
    } catch {
      questionsGrid.innerHTML = `<div class="empty-filter">Could not load questions from API.</div>`;
    }
  }

  async function openAudit() {
    auditDialog.showModal();
    auditBody.innerHTML = "<p>Loading audit report&hellip;</p>";
    try {
      const res = await fetch("/api/audit");
      const a = await res.json();
      const checks = Object.entries(a.checks || {})
        .map(([k, ok]) => `<div class="check-item ${ok ? "check-pass" : "check-fail"}"><span>${escapeHtml(k)}</span><strong>${ok ? "PASS" : "CHECK"}</strong></div>`).join("");
      const tables = (a.tables || [])
        .map(t => `<tr><td>${escapeHtml(t.table_id)}</td><td>Printed p. ${t.printed_page} (PDF p. ${t.pdf_page})</td><td>${t.rows} &times; ${t.cols}</td><td>${escapeHtml(t.engine)}</td></tr>`).join("");
      const inc = (a.known_source_inconsistencies || [])
        .map(i => `<li><strong>${escapeHtml(i.topic)}:</strong> ${escapeHtml(i.details)}</li>`).join("");
      auditBody.innerHTML = `
        <p><strong>Source:</strong> ${escapeHtml(a.source_pdf)} &middot; <strong>Pages:</strong> ${a.total_pdf_pages} &middot; <strong>Tables:</strong> ${a.total_tables_extracted}</p>
        <div class="audit-checks">${checks}</div>
        <h3>Extracted Tables (6)</h3>
        <table class="audit-table"><thead><tr><th>ID</th><th>Page</th><th>Rows &times; Cols</th><th>Engine</th></tr></thead><tbody>${tables}</tbody></table>
        <h3>Preserved Source Inconsistencies</h3><ul>${inc}</ul>`;
    } catch {
      auditBody.innerHTML = "<p>Audit report unavailable.</p>";
    }
  }

  // Events
  filterInput.addEventListener("input", () => renderOfficialCards(filterInput.value));
  clearFilterBtn.addEventListener("click", () => { filterInput.value = ""; renderOfficialCards(""); filterInput.focus(); });
  chatForm.addEventListener("submit", (e) => { e.preventDefault(); askQuestion(questionInput.value); });
  questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); askQuestion(questionInput.value); }
  });
  questionInput.addEventListener("input", () => {
    questionInput.style.height = "auto";
    questionInput.style.height = Math.min(questionInput.scrollHeight, 140) + "px";
  });
  clearBtn.addEventListener("click", () => {
    conversation = [];
    saveConversation();
    renderConversation();
    renderInspector(null);
    closeDrawer();
    filterInput.value = "";
    renderOfficialCards("");
    contentScroll.scrollTop = 0;
  });
  showQuestionsBtn.addEventListener("click", () => {
    heroSection.scrollIntoView({ behavior: "smooth", block: "start" });
  });
  inspectorToggle.addEventListener("click", () => {
    if (evidenceDrawer.classList.contains("open")) closeDrawer();
    else openDrawer("inspector");
  });
  closeDrawerBtn.addEventListener("click", closeDrawer);
  tabEvidence.addEventListener("click", () => switchTab("evidence"));
  tabInspector.addEventListener("click", () => switchTab("inspector"));
  prevPageBtn.addEventListener("click", () => setPagePreview(currentPdfPage - 1));
  nextPageBtn.addEventListener("click", () => setPagePreview(currentPdfPage + 1));
  auditBtn.addEventListener("click", openAudit);
  closeAuditBtn.addEventListener("click", () => auditDialog.close());
  auditDialog.addEventListener("click", (e) => { if (e.target === auditDialog) auditDialog.close(); });

  // Init
  loadHealth();
  loadOfficialQuestions();
  renderConversation();
})();
