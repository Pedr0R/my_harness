import { useEffect, useState } from "react";
import type { FormEvent, ReactElement } from "react";
import {
  WEB_THEMES,
  type ProviderSummary,
  type SavedSessionMeta,
  type SessionMetrics,
  type WebTheme,
} from "../models/harnessTypes";
import { formatCostLimitUsd, formatCostUsd } from "../services/diffFormatter";
import { RigMascot } from "./RigMascot";

export interface ProviderFeedback {
  readonly message: string;
  readonly kind: "ok" | "error";
}

export interface SidebarProps {
  readonly version: string;
  readonly isDesktop: boolean;
  readonly isOpen: boolean;
  readonly isStreaming: boolean;
  readonly activeSessionId: string;
  readonly sessions: readonly SavedSessionMeta[];
  readonly metrics: SessionMetrics;
  readonly provider: ProviderSummary;
  readonly providerFeedback: ProviderFeedback | null;
  readonly theme: WebTheme;
  readonly onCloseMobile: () => void;
  readonly onCreateNewSession: () => Promise<void>;
  readonly onSelectSession: (sessionId: string) => Promise<void>;
  readonly onApplyProvider: (provider: string, model: string) => Promise<void>;
  readonly onUpdateTheme: (theme: WebTheme) => Promise<void>;
}

function progressClass(percent: number): string {
  if (percent >= 95) return "progress-fill is-danger";
  if (percent >= 80) return "progress-fill is-warn";
  return "progress-fill";
}

export function Sidebar({
  version,
  isDesktop,
  isOpen,
  isStreaming,
  activeSessionId,
  sessions,
  metrics,
  provider,
  providerFeedback,
  theme,
  onCloseMobile,
  onCreateNewSession,
  onSelectSession,
  onApplyProvider,
  onUpdateTheme,
}: SidebarProps): ReactElement {
  const availableProviders =
    provider.availableProviders.length > 0 ? provider.availableProviders : [provider.name || "gemini"];

  const [selectedProvider, setSelectedProvider] = useState(provider.name || availableProviders[0] || "gemini");
  const [modelInput, setModelInput] = useState(provider.model);
  const [applyingProvider, setApplyingProvider] = useState(false);

  useEffect(() => {
    if (provider.name) setSelectedProvider(provider.name);
  }, [provider.name]);

  useEffect(() => {
    setModelInput(provider.model);
  }, [provider.model]);

  const versionLabel = version.startsWith("v") ? version : `v${version}`;
  const interactionsLabel = `${metrics.interactions} ${metrics.interactions === 1 ? "interação" : "interações"}`;
  const turnsLabel = metrics.maxTurns > 0 ? `${metrics.nTurns} / ${metrics.maxTurns}` : `${metrics.nTurns}`;
  const turnPct = metrics.maxTurns > 0 ? Math.min(100, Math.round((metrics.nTurns / metrics.maxTurns) * 100)) : 0;
  const costLabel =
    metrics.maxCost > 0
      ? `${formatCostUsd(metrics.cost)} / ${formatCostLimitUsd(metrics.maxCost)}`
      : formatCostUsd(metrics.cost);
  const costPct = metrics.maxCost > 0 ? Math.min(100, Math.round((metrics.cost / metrics.maxCost) * 100)) : 0;

  async function handleProviderSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (applyingProvider || isStreaming) return;
    setApplyingProvider(true);
    try {
      await onApplyProvider(selectedProvider, modelInput);
    } finally {
      setApplyingProvider(false);
    }
  }

  return (
    <aside id="sidebar" className={`sidebar${isOpen ? " is-open" : ""}`} aria-label="Sessões e controles">
      <div className="sidebar-header">
        <div className="brand-lockup">
          <RigMascot variant="compact" />
          <div className="brand-text">
            <span className="brand-title">
              <span className="brand-glyph" aria-hidden="true">◈</span> myhns
            </span>
            <span id="version-badge" className="version-badge">{versionLabel}</span>
            {isDesktop ? <span className="desktop-badge" data-testid="desktop-badge">Desktop</span> : null}
          </div>
        </div>
        <button id="sidebar-close-btn" className="icon-btn sidebar-close-btn" type="button" aria-label="Fechar barra lateral" onClick={onCloseMobile}>
          ✕
        </button>
      </div>

      <div className="sidebar-action">
        <button id="new-session-btn" className="btn btn-primary btn-full" type="button" disabled={isStreaming} data-testid="new-session-btn" onClick={() => { void onCreateNewSession(); }}>
          <span aria-hidden="true">+</span> Nova sessão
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
                  key={session.sessionId}
                  type="button"
                  role="listitem"
                  className={`session-item${isActive ? " is-active" : ""}`}
                  data-session-id={session.sessionId}
                  disabled={isStreaming}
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

      <section className="sidebar-section" aria-label="Métricas da sessão">
        <div className="card metrics-card" data-testid="metrics-card">
          <div className="card-header">
            <h2 className="section-title">Métricas</h2>
            <span id="metric-interactions" className="metric-chip" title="Interações na sessão">{interactionsLabel}</span>
          </div>
          <div className="metric-row">
            <div className="metric-labels">
              <span className="metric-label">Turnos</span>
              <span id="metric-turns-text" className="metric-value">{turnsLabel}</span>
            </div>
            <div className="progress-track" role="progressbar" aria-label="Progresso de turnos" aria-valuenow={turnPct} aria-valuemin={0} aria-valuemax={100}>
              <div id="metric-turns-bar" className={progressClass(turnPct)} style={{ width: `${turnPct}%` }} />
            </div>
          </div>
          <div className="metric-row">
            <div className="metric-labels">
              <span className="metric-label">Custo est.</span>
              <span id="metric-cost-text" className="metric-value">{costLabel}</span>
            </div>
            <div className="progress-track" role="progressbar" aria-label="Progresso de custo" aria-valuenow={costPct} aria-valuemin={0} aria-valuemax={100}>
              <div id="metric-cost-bar" className={progressClass(costPct)} style={{ width: `${costPct}%` }} />
            </div>
          </div>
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

            <button id="provider-apply-btn" className="btn btn-secondary btn-full" type="submit" disabled={applyingProvider || isStreaming} data-testid="provider-apply-btn">
              Aplicar
            </button>

            {providerFeedback ? (
              <div id="provider-feedback" className={`inline-feedback ${providerFeedback.kind === "ok" ? "is-ok" : "is-error"}`} role="status" aria-live="polite">
                {providerFeedback.message}
              </div>
            ) : null}
          </form>
        </div>
      </section>

      <section className="sidebar-section sidebar-footer" aria-label="Seletor de tema">
        <h2 className="section-title">Tema</h2>
        <div className="theme-segmented" role="group" aria-label="Escolher tema visual">
          {WEB_THEMES.map((themeOption) => {
            const active = theme === themeOption;
            return (
              <button
                key={themeOption}
                type="button"
                className={`theme-btn${active ? " is-active" : ""}`}
                data-theme-value={themeOption}
                data-testid={`theme-btn-${themeOption}`}
                aria-pressed={active}
                onClick={() => { void onUpdateTheme(themeOption); }}
              >
                {themeOption}
              </button>
            );
          })}
        </div>
      </section>
    </aside>
  );
}
