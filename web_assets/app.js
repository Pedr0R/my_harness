"use strict";

(() => {
  const VALID_THEMES = ["dark", "light", "colorblind"];
  const DEFAULT_AGENT_NAME = "SWE-Agent";
  const GUARDRAIL_DEFS = [
    { key: "path_sandboxing", label: "path_sandboxing" },
    { key: "command_safety", label: "command_safety" },
    { key: "secrets_redaction", label: "secrets_redaction" },
    { key: "loop_detection", label: "loop_detection" },
  ];

  const CODE_KEYWORDS = new Set([
    "async", "await", "break", "case", "catch", "class", "const", "continue",
    "def", "default", "del", "elif", "else", "enum", "export", "extends",
    "false", "False", "finally", "for", "from", "function", "if", "import",
    "in", "interface", "is", "lambda", "let", "match", "new", "nil", "none",
    "None", "not", "null", "or", "pass", "public", "private", "raise", "return",
    "self", "static", "struct", "super", "switch", "this", "throw", "true",
    "True", "try", "type", "typeof", "undefined", "var", "void", "while",
    "with", "yield",
  ]);

  const state = {
    version: "0.1.0",
    workspace: "",
    theme: "dark",
    provider: "",
    model: "",
    availableProviders: [],
    autoApprove: false,
    busy: false,
    isStreaming: false,
    guardrails: {},
    checkpoint: {
      status: "indisponível",
      availableUndos: 0,
    },
    metrics: {
      interactions: 0,
      nTurns: 0,
      maxTurns: 0,
      cost: 0,
      maxCost: 0,
    },
    sessionId: "",
    history: [],
    sessions: [],
    pendingApproval: null,
    submittingApproval: false,
  };

  const el = {
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    sidebarToggleBtn: document.getElementById("sidebar-toggle-btn"),
    sidebarCloseBtn: document.getElementById("sidebar-close-btn"),
    versionBadge: document.getElementById("version-badge"),
    emptyVersion: document.getElementById("empty-version"),
    newSessionBtn: document.getElementById("new-session-btn"),
    sessionsList: document.getElementById("sessions-list"),
    sessionsCount: document.getElementById("sessions-count"),
    metricInteractions: document.getElementById("metric-interactions"),
    metricTurnsText: document.getElementById("metric-turns-text"),
    metricTurnsBar: document.getElementById("metric-turns-bar"),
    metricCostText: document.getElementById("metric-cost-text"),
    metricCostBar: document.getElementById("metric-cost-bar"),
    providerForm: document.getElementById("provider-form"),
    providerSelect: document.getElementById("provider-select"),
    modelInput: document.getElementById("model-input"),
    providerApplyBtn: document.getElementById("provider-apply-btn"),
    providerFeedback: document.getElementById("provider-feedback"),
    themeButtons: Array.from(document.querySelectorAll(".theme-btn")),
    workspacePill: document.getElementById("workspace-pill"),
    workspacePath: document.getElementById("workspace-path"),
    providerModelPill: document.getElementById("provider-model-pill"),
    checkpointPill: document.getElementById("checkpoint-pill"),
    checkpointText: document.getElementById("checkpoint-text"),
    undoBtn: document.getElementById("undo-btn"),
    undoPopover: document.getElementById("undo-popover"),
    undoConfirmBtn: document.getElementById("undo-confirm-btn"),
    undoCancelBtn: document.getElementById("undo-cancel-btn"),
    guardrailsPill: document.getElementById("guardrails-pill"),
    guardrailsText: document.getElementById("guardrails-text"),
    guardrailsPopover: document.getElementById("guardrails-popover"),
    guardrailsList: document.getElementById("guardrails-list"),
    autoApproveToggle: document.getElementById("auto-approve-toggle"),
    chatScroll: document.getElementById("chat-scroll"),
    emptyState: document.getElementById("empty-state"),
    emptyWorkspace: document.getElementById("empty-workspace"),
    emptyGuardrails: document.getElementById("empty-guardrails"),
    emptyModel: document.getElementById("empty-model"),
    messagesContainer: document.getElementById("messages-container"),
    hitlContainer: document.getElementById("hitl-container"),
    hitlToolName: document.getElementById("hitl-tool-name"),
    hitlAgentBadge: document.getElementById("hitl-agent-badge"),
    hitlRuleBadge: document.getElementById("hitl-rule-badge"),
    hitlPreview: document.getElementById("hitl-preview"),
    hitlReasonInput: document.getElementById("hitl-reason-input"),
    hitlApproveBtn: document.getElementById("hitl-approve-btn"),
    hitlRejectBtn: document.getElementById("hitl-reject-btn"),
    hitlApproveAllBtn: document.getElementById("hitl-approve-all-btn"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    sendBtn: document.getElementById("send-btn"),
    streamStatusHint: document.getElementById("stream-status-hint"),
    toastStack: document.getElementById("toast-stack"),
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function sanitizeUrl(rawUrl) {
    const trimmed = String(rawUrl || "").trim();
    if (/^(https?:|mailto:)/i.test(trimmed)) {
      return trimmed;
    }
    return null;
  }

  function highlightCode(rawCode) {
    const src = String(rawCode ?? "");
    const tokenRe = /(#.*$|\/\/.*$|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|\b\d+(?:\.\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/gm;
    let out = "";
    let lastIndex = 0;
    let match;

    while ((match = tokenRe.exec(src)) !== null) {
      if (match.index > lastIndex) {
        out += escapeHtml(src.slice(lastIndex, match.index));
      }
      const token = match[0];
      let cls = "";
      if (token.startsWith("#") || token.startsWith("//") || token.startsWith("/*")) {
        cls = "tok-cmt";
      } else if (token.startsWith('"') || token.startsWith("'") || token.startsWith("`")) {
        cls = "tok-str";
      } else if (/^\d/.test(token)) {
        cls = "tok-num";
      } else if (CODE_KEYWORDS.has(token)) {
        cls = "tok-kw";
      }
      out += cls ? `<span class="${cls}">${escapeHtml(token)}</span>` : escapeHtml(token);
      lastIndex = tokenRe.lastIndex;
    }

    if (lastIndex < src.length) {
      out += escapeHtml(src.slice(lastIndex));
    }
    return out;
  }

  function renderInlineMarkdown(rawText) {
    const inlineCodes = [];
    let work = String(rawText ?? "").replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = inlineCodes.push(`<code class="inline-code">${escapeHtml(code)}</code>`) - 1;
      return `\u0000IC${idx}\u0000`;
    });

    work = escapeHtml(work);

    work = work.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
      const safe = sanitizeUrl(url);
      if (!safe) {
        return `${label} (${url})`;
      }
      return `<a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
    });

    work = work.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    work = work.replace(/~~([^~]+)~~/g, "<del>$1</del>");
    work = work.replace(/(^|[\s(])\*([^*\n]+)\*(?=$|[\s).,!?:;])/g, "$1<em>$2</em>");

    work = work.replace(/\u0000IC(\d+)\u0000/g, (_, idx) => inlineCodes[Number(idx)] || "");
    return work;
  }

  function renderMarkdown(rawMarkdown) {
    const normalized = String(rawMarkdown ?? "").replace(/\r\n?/g, "\n");
    const codeBlocks = [];

    const withPlaceholders = normalized.replace(/```([A-Za-z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const cleanCode = code.endsWith("\n") ? code.slice(0, -1) : code;
      const langLabel = lang ? escapeHtml(lang) : "text";
      const encodedRaw = encodeURIComponent(cleanCode);
      const html =
        `<div class="code-block">` +
          `<div class="code-block-header">` +
            `<span>${langLabel}</span>` +
            `<button type="button" class="code-copy-btn" data-copy-raw="${encodedRaw}">Copiar</button>` +
          `</div>` +
          `<pre><code>${highlightCode(cleanCode)}</code></pre>` +
        `</div>`;
      const idx = codeBlocks.push(html) - 1;
      return `\n\u0000CB${idx}\u0000\n`;
    });

    const lines = withPlaceholders.split("\n");
    const chunks = [];
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      if (!trimmed) {
        i += 1;
        continue;
      }

      const cbMatch = trimmed.match(/^\u0000CB(\d+)\u0000$/);
      if (cbMatch) {
        chunks.push(codeBlocks[Number(cbMatch[1])] || "");
        i += 1;
        continue;
      }

      if (/^(?:---|\*\*\*|___)\s*$/.test(trimmed)) {
        chunks.push("<hr>");
        i += 1;
        continue;
      }

      const headingMatch = line.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        chunks.push(`<h${level}>${renderInlineMarkdown(headingMatch[2].trim())}</h${level}>`);
        i += 1;
        continue;
      }

      if (/^>\s?/.test(trimmed)) {
        const quoteLines = [];
        while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
          quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i += 1;
        }
        chunks.push(`<blockquote>${quoteLines.map(renderInlineMarkdown).join("<br>")}</blockquote>`);
        continue;
      }

      if (/^[-*]\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          items.push(`<li>${renderInlineMarkdown(lines[i].trim().replace(/^[-*]\s+/, ""))}</li>`);
          i += 1;
        }
        chunks.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      if (/^\d+\.\s+/.test(trimmed)) {
        const items = [];
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items.push(`<li>${renderInlineMarkdown(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
          i += 1;
        }
        chunks.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      if (trimmed.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
        const parseRow = (row) =>
          row.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const headers = parseRow(lines[i]);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim().includes("|")) {
          rows.push(parseRow(lines[i]));
          i += 1;
        }
        const thead = `<thead><tr>${headers.map((h) => `<th>${renderInlineMarkdown(h)}</th>`).join("")}</tr></thead>`;
        const tbody = `<tbody>${rows
          .map((r) => `<tr>${r.map((c) => `<td>${renderInlineMarkdown(c)}</td>`).join("")}</tr>`)
          .join("")}</tbody>`;
        chunks.push(`<div class="md-table-wrap"><table>${thead}${tbody}</table></div>`);
        continue;
      }

      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^\u0000CB\d+\u0000$/.test(lines[i].trim()) &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^>\s?/.test(lines[i].trim()) &&
        !/^[-*]\s+/.test(lines[i].trim()) &&
        !/^\d+\.\s+/.test(lines[i].trim()) &&
        !/^(?:---|\*\*\*|___)\s*$/.test(lines[i].trim())
      ) {
        paraLines.push(lines[i]);
        i += 1;
      }
      chunks.push(`<p>${paraLines.map(renderInlineMarkdown).join("<br>")}</p>`);
    }

    return chunks.join("");
  }

  function renderDiffHtml(diffText) {
    const lines = String(diffText ?? "").replace(/\r\n?/g, "\n").split("\n");
    const rendered = lines.map((line) => {
      let cls = "diff-ctx";
      if (line.startsWith("@@")) {
        cls = "diff-hunk";
      } else if (line.startsWith("+++") || line.startsWith("---")) {
        cls = "diff-meta";
      } else if (line.startsWith("+")) {
        cls = "diff-add";
      } else if (line.startsWith("-")) {
        cls = "diff-del";
      }
      return `<div class="diff-line ${cls}">${escapeHtml(line || " ")}</div>`;
    });
    return `<div class="diff-view">${rendered.join("")}</div>`;
  }

  function synthesizeSearchReplaceDiff(args) {
    const path = args?.path ? `--- ${args.path}\n+++ ${args.path}\n@@ search_replace @@\n` : "@@ search_replace @@\n";
    const oldVal = args?.old_string ?? args?.search ?? "";
    const newVal = args?.new_string ?? args?.replace ?? "";
    const delLines = String(oldVal).replace(/\r\n?/g, "\n").split("\n").map((l) => `- ${l}`);
    const addLines = String(newVal).replace(/\r\n?/g, "\n").split("\n").map((l) => `+ ${l}`);
    return `${path}${delLines.join("\n")}\n${addLines.join("\n")}`;
  }

  function summarizeToolArgs(toolName, args) {
    if (!args || typeof args !== "object") {
      return "";
    }
    const clean = (val) => String(val ?? "").replace(/\s+/g, " ").trim();
    if (toolName === "bash" && args.cmd) return clean(args.cmd);
    if (args.path) return clean(args.path);
    if (args.pattern) return clean(args.pattern);
    if (args.query) return clean(args.query);
    if (args.task) return clean(args.task);
    if (toolName === "apply_patch" && typeof args.patch === "string") {
      const firstFile = args.patch.match(/^\+\+\+\s+(?:b\/)?(.+)$/m);
      return firstFile ? firstFile[1].trim() : `${args.patch.length} chars`;
    }
    const entries = Object.entries(args);
    if (entries.length === 0) return "";
    return clean(entries.map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`).join(", "));
  }

  function formatCost(val) {
    const num = Number(val);
    if (!Number.isFinite(num)) return "$0.0000";
    return `$${num.toFixed(4)}`;
  }

  function formatCostLimit(val) {
    const num = Number(val);
    if (!Number.isFinite(num)) return "$0.00";
    return num >= 1 ? `$${num.toFixed(2)}` : `$${num.toFixed(4)}`;
  }

  function detectToolFailure(payload) {
    if (typeof payload.failed === "boolean") {
      return payload.failed;
    }
    if (payload.ok === false || payload.is_error === true) {
      return true;
    }
    const output = String(payload.tool_output ?? payload.output ?? "").trim();
    if (!output) return false;
    const firstLine = output.split(/\r?\n/, 1)[0].toLowerCase();
    return (
      firstLine.startsWith("erro") ||
      firstLine.startsWith("error") ||
      firstLine.startsWith("[erro") ||
      firstLine.startsWith("blocked") ||
      firstLine.startsWith("ação recusada")
    );
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const text = await resp.text();
    let data = {};
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = { message: text };
      }
    }
    if (!resp.ok) {
      const msg = data.detail || data.error || data.message || `HTTP ${resp.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  function normalizeGuardrails(raw) {
    const details = raw && typeof raw.details === "object" && raw.details !== null ? raw.details : {};
    const result = {};
    for (const def of GUARDRAIL_DEFS) {
      result[def.key] = typeof details[def.key] === "boolean" ? details[def.key] : true;
    }
    return result;
  }

  function normalizeCheckpoint(raw) {
    if (!raw || typeof raw !== "object") {
      return { status: "desabilitado", availableUndos: 0 };
    }
    return {
      status: String(raw.status || "indisponível"),
      availableUndos: Number(raw.available_undos ?? 0) || 0,
    };
  }

  function applyStatePayload(rawPayload, { rerenderHistory = false } = {}) {
    if (!rawPayload || typeof rawPayload !== "object") return;
    const payload = rawPayload.state && typeof rawPayload.state === "object" ? rawPayload.state : rawPayload;

    if (payload.version) state.version = String(payload.version);
    if (payload.workspace) state.workspace = String(payload.workspace);
    if (payload.theme && VALID_THEMES.includes(payload.theme)) {
      state.theme = payload.theme;
      applyThemeToDom(state.theme);
    }

    if (payload.provider && typeof payload.provider === "object") {
      if (payload.provider.name !== undefined) state.provider = String(payload.provider.name || "");
      if (payload.provider.model !== undefined) state.model = String(payload.provider.model || "");
      if (Array.isArray(payload.provider.available_providers)) {
        state.availableProviders = payload.provider.available_providers.map(String);
      }
    }

    if (payload.permissions && typeof payload.permissions === "object" && payload.permissions.auto_approve !== undefined) {
      state.autoApprove = Boolean(payload.permissions.auto_approve);
    }

    if (typeof payload.phase === "string") {
      state.busy = payload.phase !== "idle";
    }

    if (payload.guardrails) {
      state.guardrails = normalizeGuardrails(payload.guardrails);
    }
    if (payload.checkpoint) {
      state.checkpoint = normalizeCheckpoint(payload.checkpoint);
    }

    if (payload.metrics && typeof payload.metrics === "object") {
      const metrics = payload.metrics;
      state.metrics = {
        interactions: Number(metrics.interactions ?? state.metrics.interactions) || 0,
        nTurns: Number(metrics.n_turns ?? state.metrics.nTurns) || 0,
        maxTurns: Number(metrics.max_turns ?? state.metrics.maxTurns) || 0,
        cost: Number(metrics.cost ?? state.metrics.cost) || 0,
        maxCost: Number(metrics.max_cost ?? state.metrics.maxCost) || 0,
      };
    }

    if (Array.isArray(payload.sessions)) {
      state.sessions = payload.sessions;
    }

    if (payload.session && typeof payload.session === "object") {
      if (payload.session.session_id) {
        state.sessionId = String(payload.session.session_id);
      }
      if (Array.isArray(payload.session.history)) {
        state.history = payload.session.history;
      }
    }

    if ("pending_approval" in payload) {
      state.pendingApproval = payload.pending_approval || null;
    }

    renderChrome();
    if (rerenderHistory) {
      renderHistory();
    }
    renderHitlCard();
  }

  function applyThemeToDom(themeName) {
    const resolved = VALID_THEMES.includes(themeName) ? themeName : "dark";
    document.documentElement.dataset.theme = resolved;
    try {
      localStorage.setItem("myhns-theme", resolved);
    } catch {
    }
    for (const btn of el.themeButtons) {
      const active = btn.dataset.themeValue === resolved;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
  }

  function renderChrome() {
    const verText = state.version.startsWith("v") ? state.version : `v${state.version}`;
    el.versionBadge.textContent = verText;
    el.emptyVersion.textContent = verText;

    const ws = state.workspace || "—";
    el.workspacePath.textContent = ws;
    el.workspacePill.title = ws;
    el.emptyWorkspace.textContent = ws;

    const pmLabel = [state.provider, state.model].filter(Boolean).join(" · ") || "—";
    el.providerModelPill.textContent = pmLabel;
    el.emptyModel.textContent = pmLabel;

    const providers = state.availableProviders.length > 0
      ? state.availableProviders
      : (state.provider ? [state.provider] : ["gemini"]);
    const currentOptions = Array.from(el.providerSelect.options).map((o) => o.value);
    const sameOptions = currentOptions.length === providers.length && currentOptions.every((v, idx) => v === providers[idx]);
    if (!sameOptions) {
      el.providerSelect.innerHTML = "";
      for (const p of providers) {
        const opt = document.createElement("option");
        opt.value = p;
        opt.textContent = p;
        el.providerSelect.appendChild(opt);
      }
    }
    if (document.activeElement !== el.providerSelect && state.provider) {
      el.providerSelect.value = state.provider;
    }
    if (document.activeElement !== el.modelInput) {
      el.modelInput.value = state.model;
    }

    const activeCount = GUARDRAIL_DEFS.filter((d) => state.guardrails[d.key] !== false).length;
    const totalCount = GUARDRAIL_DEFS.length;
    const guardrailsLabel = `${activeCount}/${totalCount} ativos`;
    el.guardrailsText.textContent = guardrailsLabel;
    el.emptyGuardrails.textContent = guardrailsLabel;
    const gDot = el.guardrailsPill.querySelector(".status-dot");
    if (gDot) {
      gDot.className = `status-dot ${activeCount === totalCount ? "status-dot--ok" : "status-dot--warn"}`;
    }
    el.guardrailsList.innerHTML = "";
    for (const def of GUARDRAIL_DEFS) {
      const isOn = state.guardrails[def.key] !== false;
      const li = document.createElement("li");
      li.className = "guardrail-item";
      const nameSpan = document.createElement("span");
      nameSpan.className = "guardrail-name";
      nameSpan.textContent = def.label;
      const stateSpan = document.createElement("span");
      stateSpan.className = `guardrail-state ${isOn ? "is-on" : "is-off"}`;
      stateSpan.textContent = isOn ? "✓ ativo" : "✕ inativo";
      li.append(nameSpan, stateSpan);
      el.guardrailsList.appendChild(li);
    }

    const cp = state.checkpoint;
    const cpDot = el.checkpointPill.querySelector(".status-dot");
    const undoSuffix = cp.availableUndos > 0 ? ` (${cp.availableUndos})` : "";
    el.checkpointText.textContent = `Git: ${cp.status}${undoSuffix}`;
    if (cpDot) {
      const dotCls = cp.status === "ativo"
        ? "status-dot--ok"
        : cp.status === "desabilitado"
          ? "status-dot--warn"
          : "status-dot--error";
      cpDot.className = `status-dot ${dotCls}`;
    }
    const locked = state.busy || state.isStreaming;
    el.undoBtn.disabled = cp.availableUndos <= 0 || locked;

    el.autoApproveToggle.classList.toggle("is-active", state.autoApprove);
    el.autoApproveToggle.setAttribute("aria-pressed", String(state.autoApprove));

    const m = state.metrics;
    el.metricInteractions.textContent = `${m.interactions} ${m.interactions === 1 ? "interação" : "interações"}`;
    el.metricTurnsText.textContent = m.maxTurns > 0 ? `${m.nTurns} / ${m.maxTurns}` : `${m.nTurns}`;
    const turnPct = m.maxTurns > 0 ? Math.min(100, Math.round((m.nTurns / m.maxTurns) * 100)) : 0;
    el.metricTurnsBar.style.width = `${turnPct}%`;
    el.metricTurnsBar.className = `progress-fill ${turnPct >= 95 ? "is-danger" : turnPct >= 80 ? "is-warn" : ""}`.trim();

    el.metricCostText.textContent = m.maxCost > 0
      ? `${formatCost(m.cost)} / ${formatCostLimit(m.maxCost)}`
      : formatCost(m.cost);
    const costPct = m.maxCost > 0 ? Math.min(100, Math.round((m.cost / m.maxCost) * 100)) : 0;
    el.metricCostBar.style.width = `${costPct}%`;
    el.metricCostBar.className = `progress-fill ${costPct >= 95 ? "is-danger" : costPct >= 80 ? "is-warn" : ""}`.trim();

    renderSessionsList();

    const inputBlocked = state.isStreaming || Boolean(state.pendingApproval);
    el.sendBtn.disabled = inputBlocked;
    el.newSessionBtn.disabled = state.isStreaming;
    el.streamStatusHint.textContent = state.pendingApproval
      ? "Aguardando aprovação humana…"
      : state.isStreaming
        ? "Agente em execução…"
        : "";
  }

  function renderSessionsList() {
    el.sessionsCount.textContent = String(state.sessions.length);
    el.sessionsList.innerHTML = "";

    if (!state.sessions.length) {
      const empty = document.createElement("div");
      empty.className = "sessions-empty";
      empty.textContent = "Nenhuma sessão salva";
      el.sessionsList.appendChild(empty);
      return;
    }

    for (const s of state.sessions) {
      const sid = String(s.session_id || "");
      const isActive = sid === state.sessionId || s.active === true;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `session-item${isActive ? " is-active" : ""}`;
      btn.setAttribute("role", "listitem");
      btn.dataset.sessionId = sid;
      btn.disabled = state.isStreaming;

      const top = document.createElement("div");
      top.className = "session-item-top";

      const idSpan = document.createElement("span");
      idSpan.className = "session-id";
      idSpan.textContent = sid;
      idSpan.title = sid;
      top.appendChild(idSpan);

      if (isActive) {
        const dot = document.createElement("span");
        dot.className = "session-active-dot";
        dot.title = "Sessão ativa";
        top.appendChild(dot);
      }

      const meta = document.createElement("div");
      meta.className = "session-meta";
      const interactions = Number(s.interactions ?? 0);
      const turns = Number(s.n_turns ?? s.turns ?? 0);
      const parts = [`${interactions} msg`, `${turns}t`];
      if (typeof s.cost === "number") {
        parts.push(formatCost(s.cost));
      }
      meta.textContent = parts.join(" · ");

      btn.append(top, meta);
      btn.addEventListener("click", () => selectSession(sid));
      el.sessionsList.appendChild(btn);
    }
  }

  function isNearBottom() {
    return el.chatScroll.scrollHeight - el.chatScroll.scrollTop - el.chatScroll.clientHeight < 120;
  }

  function scrollToBottom(force = false) {
    if (force || isNearBottom()) {
      el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
    }
  }

  function createUserBubble(text) {
    const wrap = document.createElement("article");
    wrap.className = "msg-user";

    const label = document.createElement("div");
    label.className = "msg-user-label";
    label.textContent = "❯ você";

    const body = document.createElement("div");
    body.textContent = String(text ?? "");

    wrap.append(label, body);
    return wrap;
  }

  function formatAssistantTitle(agentName) {
    if (agentName && agentName !== DEFAULT_AGENT_NAME) {
      return `myhns · ${agentName}`;
    }
    return "myhns";
  }

  function createAssistantCard(agentName = null) {
    const card = document.createElement("article");
    card.className = "msg-assistant";

    const header = document.createElement("div");
    header.className = "msg-assistant-header";

    const title = document.createElement("div");
    title.className = "msg-assistant-title";

    const glyph = document.createElement("span");
    glyph.className = "brand-glyph";
    glyph.setAttribute("aria-hidden", "true");
    glyph.textContent = "◈";

    const nameSpan = document.createElement("span");
    nameSpan.textContent = formatAssistantTitle(agentName);

    title.append(glyph, nameSpan);
    header.appendChild(title);

    const timeline = document.createElement("div");
    timeline.className = "msg-timeline";

    card.append(header, timeline);

    return {
      card,
      nameSpan,
      timeline,
      setAgentName(nextName) {
        if (nextName && nextName !== DEFAULT_AGENT_NAME) {
          nameSpan.textContent = formatAssistantTitle(nextName);
        }
      },
      setFooter(text) {
        if (!text) return;
        let footer = card.querySelector(".msg-turn-footer");
        if (!footer) {
          footer = document.createElement("div");
          footer.className = "msg-turn-footer";
          card.appendChild(footer);
        }
        footer.textContent = text;
      },
    };
  }

  function createToolCard({ toolName, toolArgs, previewKind, preview, agentName, status = "running", output = null }) {
    const details = document.createElement("details");
    details.className = "tool-card";

    const summary = document.createElement("summary");
    summary.className = "tool-summary";

    const glyph = document.createElement("span");
    glyph.className = "tool-glyph";

    const nameEl = document.createElement("span");
    nameEl.className = "tool-name";
    nameEl.textContent = toolName || "tool";

    summary.append(glyph, nameEl);

    if (agentName && agentName !== DEFAULT_AGENT_NAME) {
      const badge = document.createElement("span");
      badge.className = "subagent-badge";
      badge.textContent = agentName;
      summary.appendChild(badge);
    }

    const argPreview = document.createElement("span");
    argPreview.className = "tool-arg-preview";
    const summaryText = summarizeToolArgs(toolName, toolArgs);
    argPreview.textContent = summaryText;
    argPreview.title = summaryText;
    summary.appendChild(argPreview);

    const chevron = document.createElement("span");
    chevron.className = "tool-chevron";
    chevron.setAttribute("aria-hidden", "true");
    chevron.textContent = "▸";
    summary.appendChild(chevron);

    const body = document.createElement("div");
    body.className = "tool-body";

    const argsSection = document.createElement("div");
    const argsLabel = document.createElement("div");
    argsLabel.className = "tool-section-label";

    const isDiff =
      previewKind === "diff" ||
      (toolName === "apply_patch" && typeof toolArgs?.patch === "string") ||
      (toolName === "search_replace" && toolArgs && ("old_string" in toolArgs || "new_string" in toolArgs || "search" in toolArgs || "replace" in toolArgs));

    if (isDiff) {
      argsLabel.textContent = "Diff";
      const diffSource =
        typeof preview === "string" && preview.trim()
          ? preview
          : toolName === "apply_patch"
            ? String(toolArgs?.patch ?? "")
            : synthesizeSearchReplaceDiff(toolArgs);
      const diffWrap = document.createElement("div");
      diffWrap.innerHTML = renderDiffHtml(diffSource);
      argsSection.append(argsLabel, diffWrap);
    } else if (previewKind === "command" || (toolName === "bash" && toolArgs?.cmd)) {
      argsLabel.textContent = "Comando";
      const pre = document.createElement("pre");
      pre.className = "tool-code-pre";
      pre.textContent = `$ ${preview || toolArgs?.cmd || ""}`;
      argsSection.append(argsLabel, pre);
    } else {
      argsLabel.textContent = "Argumentos";
      const pre = document.createElement("pre");
      pre.className = "tool-code-pre";
      const display = typeof preview === "string" && preview.trim()
        ? preview
        : JSON.stringify(toolArgs || {}, null, 2);
      pre.textContent = display;
      argsSection.append(argsLabel, pre);
    }

    body.appendChild(argsSection);

    const outputSlot = document.createElement("div");
    body.appendChild(outputSlot);

    details.append(summary, body);

    const controller = {
      element: details,
      setStatus(nextStatus) {
        if (nextStatus === "done") {
          glyph.textContent = "✓";
          glyph.className = "tool-glyph is-done";
        } else if (nextStatus === "failed") {
          glyph.textContent = "✕";
          glyph.className = "tool-glyph is-failed";
        } else {
          glyph.textContent = "▸";
          glyph.className = "tool-glyph is-running";
        }
      },
      setOutput(rawOutput, failed = false) {
        this.setStatus(failed ? "failed" : "done");
        outputSlot.innerHTML = "";
        const text = String(rawOutput ?? "");
        const outDetails = document.createElement("details");
        outDetails.className = "tool-output-details";
        outDetails.open = failed;

        const outSummary = document.createElement("summary");
        const lineCount = text ? text.split(/\r?\n/).length : 0;
        outSummary.textContent = text
          ? `Saída (${lineCount} ${lineCount === 1 ? "linha" : "linhas"})`
          : "Saída (vazia)";

        const outPre = document.createElement("pre");
        outPre.className = "tool-output-pre";
        outPre.textContent = text || "(sem saída)";

        outDetails.append(outSummary, outPre);
        outputSlot.appendChild(outDetails);
      },
    };

    controller.setStatus(status);
    if (output !== null && output !== undefined) {
      controller.setOutput(output, status === "failed");
    }

    return controller;
  }

  function renderHistory() {
    el.messagesContainer.innerHTML = "";

    if (!state.history || state.history.length === 0) {
      el.emptyState.hidden = false;
      return;
    }

    el.emptyState.hidden = true;

    for (const entry of state.history) {
      if (!entry || typeof entry !== "object") continue;

      const role = String(entry.speaker || entry.role || "").toLowerCase();
      const content = typeof entry.text === "string"
        ? entry.text
        : typeof entry.content === "string"
          ? entry.content
          : "";

      if (role === "user") {
        el.messagesContainer.appendChild(createUserBubble(content));
      } else if (role === "agent" || role === "assistant" || role === "model") {
        const card = createAssistantCard(entry.agent_name || null);
        renderSavedToolCalls(card.timeline, entry.tool_calls);
        if (content) {
          const md = document.createElement("div");
          md.className = "md-body";
          md.innerHTML = renderMarkdown(content);
          card.timeline.appendChild(md);
        }
        el.messagesContainer.appendChild(card.card);
      }
    }

    scrollToBottom(true);
  }

  function renderSavedToolCalls(timelineEl, toolCalls) {
    if (!Array.isArray(toolCalls)) return;
    for (const tc of toolCalls) {
      if (!tc || typeof tc !== "object") continue;
      const failed = detectToolFailure(tc);
      const card = createToolCard({
        toolName: tc.tool_name || tc.name || "tool",
        toolArgs: tc.tool_args || tc.args || {},
        previewKind: tc.preview_kind,
        preview: tc.preview_text ?? tc.preview,
        agentName: tc.agent_name,
        status: failed ? "failed" : "done",
        output: tc.tool_output ?? tc.output ?? "",
      });
      timelineEl.appendChild(card.element);
    }
  }

  function renderHitlCard() {
    const approval = state.pendingApproval;
    if (!approval) {
      el.hitlContainer.hidden = true;
      el.hitlReasonInput.value = "";
      return;
    }

    el.hitlContainer.hidden = false;
    el.hitlToolName.textContent = approval.tool_name || "tool";

    if (approval.agent_name && approval.agent_name !== DEFAULT_AGENT_NAME) {
      el.hitlAgentBadge.textContent = approval.agent_name;
      el.hitlAgentBadge.hidden = false;
    } else {
      el.hitlAgentBadge.hidden = true;
    }

    if (approval.suggested_rule) {
      el.hitlRuleBadge.textContent = approval.suggested_rule;
      el.hitlRuleBadge.hidden = false;
    } else {
      el.hitlRuleBadge.hidden = true;
    }

    el.hitlPreview.innerHTML = "";
    const kind = approval.preview_kind || "";
    const toolArgs = approval.tool_args || approval.args || {};
    const previewText = approval.preview_text ?? approval.preview ?? approval.diff ?? approval.command;

    if (kind === "diff") {
      const diffSource = typeof previewText === "string" && previewText.trim()
        ? previewText
        : approval.tool_name === "search_replace"
          ? synthesizeSearchReplaceDiff(toolArgs)
          : String(toolArgs.patch ?? "");
      el.hitlPreview.innerHTML = renderDiffHtml(diffSource);
    } else if (kind === "command") {
      const pre = document.createElement("pre");
      pre.className = "hitl-command-pre";
      const prefix = document.createElement("span");
      prefix.className = "hitl-command-prefix";
      prefix.textContent = "$ ";
      const cmdText = document.createTextNode(String(previewText ?? toolArgs.cmd ?? ""));
      pre.append(prefix, cmdText);
      el.hitlPreview.appendChild(pre);
    } else {
      const pre = document.createElement("pre");
      pre.className = "tool-code-pre";
      pre.textContent = typeof previewText === "string"
        ? previewText
        : JSON.stringify(toolArgs, null, 2);
      el.hitlPreview.appendChild(pre);
    }

    setHitlButtonsDisabled(state.submittingApproval);
    scrollToBottom(false);
  }

  function setHitlButtonsDisabled(disabled) {
    el.hitlApproveBtn.disabled = disabled;
    el.hitlRejectBtn.disabled = disabled;
    el.hitlApproveAllBtn.disabled = disabled;
    el.hitlReasonInput.disabled = disabled;
  }

  async function submitApprovalDecision(action) {
    const approval = state.pendingApproval;
    if (!approval || !approval.approval_id || state.submittingApproval) return;

    state.submittingApproval = true;
    setHitlButtonsDisabled(true);

    const body = { action };
    if (action === "reject") {
      const reason = el.hitlReasonInput.value.trim();
      if (reason) body.reason = reason;
    }

    try {
      await apiJson(`/api/approvals/${encodeURIComponent(approval.approval_id)}`, {
        method: "POST",
        body: JSON.stringify(body),
      });
      if (action === "approve_all") {
        state.autoApprove = true;
      }
      state.pendingApproval = null;
      renderHitlCard();
      renderChrome();
    } catch (err) {
      showToast("Erro ao enviar decisão", err.message, "error");
    } finally {
      state.submittingApproval = false;
      setHitlButtonsDisabled(false);
    }
  }

  async function consumeSseStream(reader, onEvent) {
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    function dispatchBlock(rawBlock) {
      const lines = rawBlock.split(/\r?\n/);
      let eventName = "message";
      const dataLines = [];

      for (const line of lines) {
        if (!line || line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim() || "message";
        } else if (line.startsWith("data:")) {
          const val = line.slice(5);
          dataLines.push(val.startsWith(" ") ? val.slice(1) : val);
        }
      }

      if (dataLines.length === 0) return;
      const rawData = dataLines.join("\n");
      let payload;
      try {
        payload = JSON.parse(rawData);
      } catch {
        payload = { text: rawData };
      }
      onEvent(eventName, payload);
    }

    while (true) {
      const { value, done } = await reader.read();
      if (value) {
        buffer += decoder.decode(value, { stream: !done });
        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() || "";
        for (const block of parts) {
          if (block.trim()) dispatchBlock(block);
        }
      }
      if (done) {
        buffer += decoder.decode();
        if (buffer.trim()) dispatchBlock(buffer);
        break;
      }
    }
  }

  async function sendChatMessage(rawMessage) {
    const message = rawMessage.trim();
    if (!message || state.isStreaming || state.pendingApproval) return;

    if (message === "/undo") {
      clearComposer();
      if (state.checkpoint.availableUndos > 0) {
        openUndoPopover();
      } else {
        showToast("Rollback indisponível", "Não há checkpoints pendentes para reverter.", "warning");
      }
      return;
    }

    const themeCmd = message.match(/^\/theme\s+([a-z0-9_-]+)$/i);
    if (themeCmd) {
      clearComposer();
      const targetTheme = themeCmd[1].toLowerCase();
      if (VALID_THEMES.includes(targetTheme)) {
        await updateTheme(targetTheme);
      } else {
        showToast("Tema inválido", `Use: ${VALID_THEMES.join(", ")}`, "warning");
      }
      return;
    }

    clearComposer();
    el.emptyState.hidden = true;
    state.isStreaming = true;
    state.busy = true;
    renderChrome();

    el.messagesContainer.appendChild(createUserBubble(message));
    const assistant = createAssistantCard();
    el.messagesContainer.appendChild(assistant.card);

    const thinking = document.createElement("div");
    thinking.className = "thinking-indicator";
    const dots = document.createElement("span");
    dots.className = "thinking-dots";
    dots.innerHTML = "<span></span><span></span><span></span>";
    const thinkingLabel = document.createElement("span");
    thinkingLabel.textContent = "Pensando…";
    thinking.append(dots, thinkingLabel);
    assistant.timeline.appendChild(thinking);
    scrollToBottom(true);

    let activeTextEl = null;
    let activeTextBuffer = "";
    let hasReceivedTokens = false;
    let renderScheduled = false;
    let syncedFromDone = false;

    const toolCardsById = new Map();
    const runningToolsByName = new Map();

    function showThinking(label = "Pensando…") {
      thinkingLabel.textContent = label;
      thinking.hidden = false;
      assistant.timeline.appendChild(thinking);
    }

    function hideThinking() {
      thinking.hidden = true;
    }

    function flushMarkdownSegment() {
      renderScheduled = false;
      if (!activeTextEl) return;
      activeTextEl.innerHTML = renderMarkdown(activeTextBuffer);
      scrollToBottom(false);
    }

    function ensureTextSegment() {
      if (!activeTextEl) {
        activeTextEl = document.createElement("div");
        activeTextEl.className = "md-body";
        activeTextBuffer = "";
        assistant.timeline.insertBefore(activeTextEl, thinking);
      }
      return activeTextEl;
    }

    function closeTextSegment() {
      if (activeTextEl && renderScheduled) {
        flushMarkdownSegment();
      }
      activeTextEl = null;
      activeTextBuffer = "";
    }

    function handleStreamEvent(eventName, payload) {
      const data = payload && typeof payload === "object" ? payload : { text: String(payload ?? "") };

      if (data.agent_name) {
        assistant.setAgentName(data.agent_name);
      }

      switch (eventName) {
        case "status": {
          const msg = data.message || data.status || "Processando…";
          if (!activeTextEl) {
            showThinking(msg);
          }
          if (data.metrics || data.checkpoint) {
            applyStatePayload(data, { rerenderHistory: false });
          }
          break;
        }

        case "token": {
          const chunk = String(data.text ?? data.delta ?? "");
          if (!chunk) break;
          hasReceivedTokens = true;
          hideThinking();
          ensureTextSegment();
          activeTextBuffer += chunk;
          if (!renderScheduled) {
            renderScheduled = true;
            requestAnimationFrame(flushMarkdownSegment);
          }
          break;
        }

        case "tool_start": {
          closeTextSegment();
          const toolName = data.tool_name || data.name || "tool";
          const toolId = data.tool_call_id || "";
          const toolCard = createToolCard({
            toolName,
            toolArgs: data.tool_args || data.args || {},
            previewKind: data.preview_kind,
            preview: data.preview_text ?? data.preview,
            agentName: data.agent_name,
            status: "running",
          });
          assistant.timeline.insertBefore(toolCard.element, thinking);
          if (toolId) {
            toolCardsById.set(toolId, toolCard);
          }
          const stack = runningToolsByName.get(toolName) || [];
          stack.push(toolCard);
          runningToolsByName.set(toolName, stack);

          showThinking(`Executando ${toolName}…`);
          scrollToBottom(false);
          break;
        }

        case "approval_required": {
          state.pendingApproval = data;
          showThinking("Aguardando confirmação humana…");
          renderChrome();
          renderHitlCard();
          break;
        }

        case "approval_resolved": {
          if (!data.approval_id || state.pendingApproval?.approval_id === data.approval_id) {
            state.pendingApproval = null;
            renderHitlCard();
          }
          if (data.action === "approve_all") {
            state.autoApprove = true;
          }
          showThinking(data.action === "reject" ? "Ajustando plano após recusa…" : "Executando ferramenta aprovada…");
          renderChrome();
          break;
        }

        case "tool_end": {
          const toolName = data.tool_name || data.name || "tool";
          const toolId = data.tool_call_id || "";
          let card = toolId ? toolCardsById.get(toolId) : null;
          if (!card) {
            const stack = runningToolsByName.get(toolName);
            if (stack && stack.length > 0) {
              card = stack.shift();
            }
          }
          const failed = detectToolFailure(data);
          const output = data.tool_output ?? data.output ?? "";
          if (card) {
            card.setOutput(output, failed);
          } else {
            const fallbackCard = createToolCard({
              toolName,
              toolArgs: data.tool_args || data.args || {},
              agentName: data.agent_name,
              status: failed ? "failed" : "done",
              output,
            });
            assistant.timeline.insertBefore(fallbackCard.element, thinking);
          }
          showThinking("Analisando resultado…");
          scrollToBottom(false);
          break;
        }

        case "final": {
          hideThinking();
          const finalText = String(data.text ?? "");
          if (activeTextEl && renderScheduled) {
            flushMarkdownSegment();
          }
          if (!hasReceivedTokens && finalText) {
            ensureTextSegment();
            activeTextBuffer = finalText;
            flushMarkdownSegment();
          }
          closeTextSegment();

          if (data.metrics || data.checkpoint) {
            applyStatePayload(data, { rerenderHistory: false });
          }
          const turns = data.metrics?.n_turns ?? data.n_turns;
          const cost = data.metrics?.cost ?? data.cost;
          if (turns !== undefined || cost !== undefined) {
            const parts = [];
            if (turns !== undefined) parts.push(`${turns} turnos`);
            if (cost !== undefined) parts.push(formatCost(cost));
            assistant.setFooter(parts.join(" · "));
          }
          scrollToBottom(false);
          break;
        }

        case "error": {
          hideThinking();
          closeTextSegment();
          const baseMsg = data.message || data.error || "Erro durante a execução do agente.";
          const msg = data.rollback_message ? `${baseMsg} (${data.rollback_message})` : baseMsg;
          const callout = document.createElement("div");
          callout.className = "inline-error-callout";
          callout.textContent = `✕ ${msg}`;
          assistant.timeline.appendChild(callout);
          showToast("Erro na execução", msg, "error");
          scrollToBottom(false);
          break;
        }

        case "done": {
          hideThinking();
          closeTextSegment();
          if (data.state && typeof data.state === "object") {
            syncedFromDone = true;
            applyStatePayload(data.state, { rerenderHistory: false });
            const m = data.state.metrics;
            if (m && typeof m === "object") {
              const parts = [];
              if (m.n_turns !== undefined) parts.push(`${m.n_turns} turnos`);
              if (m.cost !== undefined) parts.push(formatCost(m.cost));
              if (data.state.checkpoint?.available_undos > 0) {
                parts.push("checkpoint pronto (/undo)");
              }
              if (parts.length) {
                assistant.setFooter(parts.join(" · "));
              }
            }
          }
          break;
        }

        default:
          break;
      }
    }

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message }),
      });

      if (!resp.ok) {
        const errText = await resp.text();
        let errMsg = `HTTP ${resp.status}`;
        try {
          const parsed = JSON.parse(errText);
          errMsg = parsed.detail || parsed.error || parsed.message || errMsg;
        } catch {
          if (errText) errMsg = errText;
        }
        throw new Error(errMsg);
      }

      if (!resp.body) {
        throw new Error("Stream SSE indisponível na resposta do servidor.");
      }

      await consumeSseStream(resp.body.getReader(), handleStreamEvent);
    } catch (err) {
      hideThinking();
      closeTextSegment();
      const callout = document.createElement("div");
      callout.className = "inline-error-callout";
      callout.textContent = `✕ ${err.message}`;
      assistant.timeline.appendChild(callout);
      showToast("Falha na conexão", err.message, "error");
    } finally {
      hideThinking();
      thinking.remove();
      state.isStreaming = false;
      state.busy = false;
      state.pendingApproval = null;
      renderHitlCard();
      renderChrome();
      if (!syncedFromDone) {
        await fetchState({ rerenderHistory: false });
      }
      el.chatInput.focus();
    }
  }

  async function fetchState({ rerenderHistory = false } = {}) {
    try {
      const data = await apiJson("/api/state");
      applyStatePayload(data, { rerenderHistory });
    } catch (err) {
      showToast("Erro ao sincronizar estado", err.message, "error");
    }
  }

  async function createNewSession() {
    if (state.isStreaming) return;
    try {
      const data = await apiJson("/api/sessions/new", { method: "POST" });
      if (data && (data.session || data.sessions)) {
        applyStatePayload(data, { rerenderHistory: true });
      } else {
        await fetchState({ rerenderHistory: true });
      }
      closeMobileSidebar();
      showToast("Nova sessão criada", state.sessionId || "Sessão pronta.", "success");
    } catch (err) {
      showToast("Erro ao criar sessão", err.message, "error");
    }
  }

  async function selectSession(sessionId) {
    if (!sessionId || state.isStreaming) return;
    try {
      const data = await apiJson(`/api/sessions/${encodeURIComponent(sessionId)}/select`, {
        method: "POST",
      });
      if (data && (data.session || data.sessions)) {
        applyStatePayload(data, { rerenderHistory: true });
      } else {
        await fetchState({ rerenderHistory: true });
      }
      closeMobileSidebar();
    } catch (err) {
      showToast("Erro ao trocar sessão", err.message, "error");
    }
  }

  async function updateTheme(nextTheme) {
    if (!VALID_THEMES.includes(nextTheme)) return;
    const previous = state.theme;
    state.theme = nextTheme;
    applyThemeToDom(nextTheme);
    try {
      await apiJson("/api/settings/theme", {
        method: "POST",
        body: JSON.stringify({ theme: nextTheme }),
      });
      showToast("Tema atualizado", `Tema "${nextTheme}" aplicado.`, "info");
    } catch (err) {
      state.theme = previous;
      applyThemeToDom(previous);
      showToast("Erro ao salvar tema", err.message, "error");
    }
  }

  async function applyProviderSettings(event) {
    event.preventDefault();
    const provider = el.providerSelect.value.trim();
    const model = el.modelInput.value.trim();
    el.providerApplyBtn.disabled = true;
    showProviderFeedback("", null);

    try {
      const data = await apiJson("/api/settings/provider", {
        method: "POST",
        body: JSON.stringify({ provider, model: model || null }),
      });
      applyStatePayload(data, { rerenderHistory: false });
      const label = [state.provider || provider, state.model || model].filter(Boolean).join(" · ");
      showProviderFeedback(`✓ Ativo: ${label}`, "ok");
      showToast("Provedor atualizado", label, "success");
    } catch (err) {
      showProviderFeedback(`✕ ${err.message}`, "error");
      showToast("Erro ao trocar provedor", err.message, "error");
    } finally {
      el.providerApplyBtn.disabled = false;
    }
  }

  function showProviderFeedback(message, kind) {
    if (!message) {
      el.providerFeedback.hidden = true;
      el.providerFeedback.textContent = "";
      return;
    }
    el.providerFeedback.hidden = false;
    el.providerFeedback.className = `inline-feedback ${kind === "ok" ? "is-ok" : "is-error"}`;
    el.providerFeedback.textContent = message;
  }

  async function toggleAutoApprove() {
    const nextEnabled = !state.autoApprove;
    el.autoApproveToggle.disabled = true;
    try {
      const data = await apiJson("/api/settings/auto-approve", {
        method: "POST",
        body: JSON.stringify({ enabled: nextEnabled }),
      });
      if (data && data.state) {
        applyStatePayload(data.state, { rerenderHistory: false });
      } else {
        state.autoApprove = typeof data.auto_approve === "boolean" ? data.auto_approve : nextEnabled;
        renderChrome();
      }
      showToast(
        "Auto-approve atualizado",
        state.autoApprove ? "Aprovação automática ativada na sessão." : "Confirmação humana (HitL) reativada.",
        state.autoApprove ? "warning" : "info"
      );
    } catch (err) {
      showToast("Erro ao alterar auto-approve", err.message, "error");
    } finally {
      el.autoApproveToggle.disabled = false;
    }
  }

  async function executeUndo() {
    el.undoConfirmBtn.disabled = true;
    try {
      const data = await apiJson("/api/undo", { method: "POST" });
      closePopovers();
      const details = [];
      if (data.message) details.push(data.message);
      if (Array.isArray(data.restored_files) && data.restored_files.length) {
        details.push(`Restaurados: ${data.restored_files.join(", ")}`);
      } else if (typeof data.restored_files === "number" && data.restored_files > 0) {
        details.push(`Restaurados: ${data.restored_files}`);
      }
      if (Array.isArray(data.removed_files) && data.removed_files.length) {
        details.push(`Removidos: ${data.removed_files.join(", ")}`);
      } else if (typeof data.removed_files === "number" && data.removed_files > 0) {
        details.push(`Removidos: ${data.removed_files}`);
      }
      const ok = data.ok !== false;
      showToast(
        ok ? "Rollback concluído" : "Rollback não aplicado",
        details.join(" · ") || (ok ? "Workspace restaurado." : "Nenhuma alteração revertida."),
        ok ? "success" : "warning"
      );
      if (data && data.state) {
        applyStatePayload(data.state, { rerenderHistory: false });
      } else {
        await fetchState({ rerenderHistory: false });
      }
    } catch (err) {
      showToast("Erro no rollback", err.message, "error");
    } finally {
      el.undoConfirmBtn.disabled = false;
    }
  }

  function closePopovers() {
    el.undoPopover.hidden = true;
    el.guardrailsPopover.hidden = true;
    el.guardrailsPill.setAttribute("aria-expanded", "false");
  }

  function openUndoPopover() {
    const willOpen = el.undoPopover.hidden;
    closePopovers();
    el.undoPopover.hidden = !willOpen;
  }

  function toggleGuardrailsPopover() {
    const willOpen = el.guardrailsPopover.hidden;
    closePopovers();
    el.guardrailsPopover.hidden = !willOpen;
    el.guardrailsPill.setAttribute("aria-expanded", String(willOpen));
  }

  function openMobileSidebar() {
    el.sidebar.classList.add("is-open");
    el.sidebarBackdrop.hidden = false;
  }

  function closeMobileSidebar() {
    el.sidebar.classList.remove("is-open");
    el.sidebarBackdrop.hidden = true;
  }

  function autoResizeComposer() {
    el.chatInput.style.height = "auto";
    el.chatInput.style.height = `${Math.min(el.chatInput.scrollHeight, 180)}px`;
  }

  function clearComposer() {
    el.chatInput.value = "";
    autoResizeComposer();
  }

  function showToast(title, detail = "", kind = "info") {
    const toast = document.createElement("div");
    toast.className = `toast toast--${kind}`;

    const titleEl = document.createElement("div");
    titleEl.className = "toast-title";
    titleEl.textContent = title;
    toast.appendChild(titleEl);

    if (detail) {
      const detailEl = document.createElement("div");
      detailEl.className = "toast-detail";
      detailEl.textContent = detail;
      toast.appendChild(detailEl);
    }

    el.toastStack.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 4500);
  }

  async function copyToClipboard(text, btn) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const tmp = document.createElement("textarea");
        tmp.value = text;
        tmp.style.position = "fixed";
        tmp.style.opacity = "0";
        document.body.appendChild(tmp);
        tmp.select();
        document.execCommand("copy");
        tmp.remove();
      }
      const prev = btn.textContent;
      btn.textContent = "Copiado ✓";
      setTimeout(() => {
        btn.textContent = prev;
      }, 1500);
    } catch {
      showToast("Não foi possível copiar", "Copie o trecho manualmente.", "warning");
    }
  }

  function bindEvents() {
    el.newSessionBtn.addEventListener("click", createNewSession);
    el.providerForm.addEventListener("submit", applyProviderSettings);
    el.autoApproveToggle.addEventListener("click", toggleAutoApprove);

    for (const btn of el.themeButtons) {
      btn.addEventListener("click", () => updateTheme(btn.dataset.themeValue));
    }

    el.undoBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      openUndoPopover();
    });
    el.undoCancelBtn.addEventListener("click", closePopovers);
    el.undoConfirmBtn.addEventListener("click", executeUndo);

    el.guardrailsPill.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleGuardrailsPopover();
    });

    document.addEventListener("click", (e) => {
      if (
        !el.undoPopover.hidden &&
        !el.undoPopover.contains(e.target) &&
        !el.undoBtn.contains(e.target)
      ) {
        el.undoPopover.hidden = true;
      }
      if (
        !el.guardrailsPopover.hidden &&
        !el.guardrailsPopover.contains(e.target) &&
        !el.guardrailsPill.contains(e.target)
      ) {
        el.guardrailsPopover.hidden = true;
        el.guardrailsPill.setAttribute("aria-expanded", "false");
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closePopovers();
        closeMobileSidebar();
      }
    });

    el.sidebarToggleBtn.addEventListener("click", openMobileSidebar);
    el.sidebarCloseBtn.addEventListener("click", closeMobileSidebar);
    el.sidebarBackdrop.addEventListener("click", closeMobileSidebar);

    el.hitlApproveBtn.addEventListener("click", () => submitApprovalDecision("approve"));
    el.hitlRejectBtn.addEventListener("click", () => submitApprovalDecision("reject"));
    el.hitlApproveAllBtn.addEventListener("click", () => submitApprovalDecision("approve_all"));

    el.chatInput.addEventListener("input", autoResizeComposer);
    el.chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        el.chatForm.requestSubmit();
      }
    });
    el.chatForm.addEventListener("submit", (e) => {
      e.preventDefault();
      sendChatMessage(el.chatInput.value);
    });

    for (const chip of document.querySelectorAll(".starter-chip")) {
      chip.addEventListener("click", () => {
        el.chatInput.value = chip.dataset.prompt || "";
        autoResizeComposer();
        el.chatInput.focus();
      });
    }

    el.messagesContainer.addEventListener("click", (e) => {
      const btn = e.target.closest(".code-copy-btn");
      if (!btn) return;
      const raw = decodeURIComponent(btn.dataset.copyRaw || "");
      copyToClipboard(raw, btn);
    });
  }

  function boot() {
    try {
      const cachedTheme = localStorage.getItem("myhns-theme");
      if (cachedTheme && VALID_THEMES.includes(cachedTheme)) {
        state.theme = cachedTheme;
        applyThemeToDom(cachedTheme);
      }
    } catch {
    }

    bindEvents();
    fetchState({ rerenderHistory: true });
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
