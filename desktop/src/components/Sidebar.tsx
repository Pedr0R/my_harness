import { useEffect, useState } from "react";
import type { FormEvent, ReactElement } from "react";
import {
  WEB_THEMES,
  type CheckpointSummary,
  type ProviderSummary,
  type SavedSessionMeta,
  type SessionMetrics,
  type WebTheme,
} from "../models/harnessTypes";
import { formatCostUsd } from "../services/diffFormatter";
import { IconCheck, IconClose, IconPlus } from "./Icons";

export interface ProviderFeedback {
  readonly message: string;
  readonly kind: "ok" | "error";
}

export interface SidebarProps {
  readonly isOpen: boolean;
  readonly isStreaming: boolean;
  readonly activeSessionId: string;
  readonly sessions: readonly SavedSessionMeta[];
  readonly metrics: SessionMetrics;
  readonly checkpoint: CheckpointSummary;
  readonly provider: ProviderSummary;
  readonly providerFeedback: ProviderFeedback | null;
  readonly theme: WebTheme;
  readonly onCloseMobile: () => void;
  readonly onCreateNewSession: () => Promise<void>;
  readonly onSelectSession: (sessionId: string) => Promise<void>;
  readonly onApplyProvider: (provider: string, model: string) => Promise<void>;
  readonly onUpdateTheme: (theme: WebTheme) => Promise<void>;
}

export function Sidebar({
  isOpen, isStreaming, activeSessionId, sessions, metrics, checkpoint,
  provider, providerFeedback, theme, onCloseMobile, onCreateNewSession,
  onSelectSession, onApplyProvider, onUpdateTheme,
}: SidebarProps): ReactElement {
  const availableProviders =
    provider.availableProviders.length > 0 ? provider.availableProviders : [provider.name || "gemini"];

  const [selectedProvider, setSelectedProvider] = useState(
    provider.name || availableProviders[0] || "gemini",
  );
  const [modelInput, setModelInput] = useState(provider.model);
  const [applyingProvider, setApplyingProvider] = useState(false);

  useEffect(() => {
    if (provider.name) setSelectedProvider(provider.name);
  }, [provider.name]);

  useEffect(() => {
    setModelInput(provider.model);
  }, [provider.model]);

  const turnsLabel = metrics.maxTurns > 0 ? `${metrics.nTurns} / ${metrics.maxTurns}` : `${metrics.nTurns}`;
  const gitBase = checkpoint.gitBranch || checkpoint.status;
  const gitLabel = checkpoint.availableUndos > 0 ? `${gitBase} (${checkpoint.availableUndos} undo)` : gitBase;
  const providerModelLabel = [provider.name, provider.model].filter(Boolean).join(" · ") || "-";

  async function handleProviderSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (applyingProvider || isStreaming) return;
    setApplyingProvider(true);
    try { await onApplyProvider(selectedProvider, modelInput); } finally { setApplyingProvider(false); }
  }

  return (
    <aside id="sidebar" className={`sidebar${isOpen ? " is-open" : ""}`} aria-label="Sessões e controles">
      <div className="sidebar-mobile-header">
        <span className="section-title">Navegação</span>
        <button id="sidebar-close-btn" className="icon-btn sidebar-close-btn" type="button" aria-label="Fechar barra lateral" onClick={onCloseMobile}>
          <IconClose size={14} />
        </button>
      </div>

      <div className="sidebar-action">
        <button id="new-session-btn" className="btn btn-primary btn-full sidebar-cta" type="button" disabled={isStreaming} data-testid="new-session-btn" onClick={() => { void onCreateNewSession(); }}>
          <IconPlus size={14} />
          <span>Nova Sessão</span>
        </button>
      </div>

      <section className="sidebar-section sidebar-sessions" aria-label="Sessões salvas">
        <div className="section-header">
          <h2 className="section-title">Sessões</h2>
          <span id="sessions-count" className="section-meta">{sessions.length}</span>
        </div>
        <div id="sessions-list" className="sessions-list" data-testid="sessions-list" role="list">
          {sessions.length === 0 ? (
            <div className="sessions-empty">Nenhuma sessão salva</div>
          ) : (
            sessions.map((session) => {
              const isActive = session.sessionId === activeSessionId;
              const metaText = `${session.interactions} msg · ${session.nTurns}t · ${formatCostUsd(session.cost)}`;
              return (
                <button
                  key={session.sessionId} type="button" role="listitem"
                  className={`session-item${isActive ? " is-active" : ""}`}
                  data-session-id={session.sessionId} disabled={isStreaming}
                  onClick={() => { void onSelectSession(session.sessionId); }}
                >
                  <div className="session-item-top">
                    <span className="session-id" title={session.sessionId}>{session.sessionId}</span>
                    {isActive ? <span className="session-active-dot" title="Sessão ativa" /> : null}
                  </div>
                  <div className="session-meta">{metaText}</div>
                </button>
              );
            })
          )}
        </div>
      </section>

      <section className="sidebar-section" aria-label="Provedor e modelo">
        <div className="card control-card">
          <h2 className="section-title">Provedor &amp; Modelo</h2>
          <form id="provider-form" className="provider-form" autoComplete="off" onSubmit={(event) => { void handleProviderSubmit(event); }}>
            <label className="field-label" htmlFor="provider-select">Provedor</label>
            <select id="provider-select" className="field-control" data-testid="provider-select" aria-label="Provedor de modelo" value={selectedProvider} onChange={(event) => setSelectedProvider(event.target.value)}>
              {availableProviders.map((item) => (
                <option key={item} value={item}>{item}</option>
              ))}
            </select>

            <label className="field-label" htmlFor="model-input">Modelo</label>
            <input id="model-input" className="field-control mono" type="text" placeholder="ex: gemini-2.5-flash" data-testid="model-input" aria-label="Nome do modelo" value={modelInput} onChange={(event) => setModelInput(event.target.value)} />

            <button id="provider-apply-btn" className="btn btn-secondary btn-full btn-sm" type="submit" disabled={applyingProvider || isStreaming} data-testid="provider-apply-btn">
              Aplicar
            </button>

            {providerFeedback ? (
              <div id="provider-feedback" className={`inline-feedback ${providerFeedback.kind === "ok" ? "is-ok" : "is-error"}`} role="status" aria-live="polite">
                {providerFeedback.kind === "ok" ? <IconCheck size={12} /> : <IconClose size={12} />}
                <span>{providerFeedback.message}</span>
              </div>
            ) : null}
          </form>
        </div>
      </section>

      <section className="sidebar-section" aria-label="Seletor de tema">
        <h2 className="section-title">Tema</h2>
        <div className="theme-segmented" role="group" aria-label="Escolher tema visual">
          {WEB_THEMES.map((themeOption) => {
            const active = theme === themeOption;
            return (
              <button
                key={themeOption} type="button" className={`theme-btn${active ? " is-active" : ""}`}
                data-theme-value={themeOption} data-testid={`theme-btn-${themeOption}`}
                aria-pressed={active} onClick={() => { void onUpdateTheme(themeOption); }}
              >
                {themeOption}
              </button>
            );
          })}
        </div>
      </section>

      <section className="sidebar-telemetry-footer" aria-label="Telemetria do harness">
        <div className="telemetry-footer-card" data-testid="metrics-card">
          <h2 className="section-title">Telemetria do Harness</h2>
          <div className="telemetry-kv-row">
            <span className="telemetry-kv-key">Turnos: <strong className="mono">{turnsLabel}</strong></span>
            <span className="telemetry-kv-val mono">Custo: {formatCostUsd(metrics.cost)}</span>
          </div>
          <div className="telemetry-kv-row">
            <span className="telemetry-kv-key">Git</span>
            <span className="telemetry-kv-val mono" title={gitLabel}>{gitLabel}</span>
          </div>
          <div className="telemetry-kv-row">
            <span className="telemetry-kv-key">Model</span>
            <span className="telemetry-kv-val mono" title={providerModelLabel}>{providerModelLabel}</span>
          </div>
        </div>
      </section>
    </aside>
  );
}
