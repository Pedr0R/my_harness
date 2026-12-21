import { useEffect, useRef, useState } from "react";
import type { ReactElement } from "react";
import {
  GUARDRAIL_KEYS,
  type GuardrailsSummary,
  type RunPhase,
  type SessionMetrics,
} from "../models/harnessTypes";
import { formatCostLimitUsd, formatCostUsd } from "../services/diffFormatter";
import { IconAlert, IconCheck, IconClose, IconShield } from "./Icons";

export interface BottomStatusBarProps {
  readonly phase: RunPhase;
  readonly metrics: SessionMetrics;
  readonly guardrails: GuardrailsSummary;
  readonly autoApprove: boolean;
  readonly onToggleAutoApprove: () => Promise<void>;
}

function phaseLabel(phase: RunPhase): string {
  switch (phase) {
    case "idle":
      return "IDLE";
    case "streaming":
      return "RUNNING";
    case "awaiting_approval":
      return "APPROVAL";
    default: {
      const _exhaustive: never = phase;
      return _exhaustive;
    }
  }
}

function renderPhaseIndicator(phase: RunPhase): ReactElement {
  switch (phase) {
    case "idle":
      return <span className="status-dot status-dot--ok" aria-hidden="true" />;
    case "streaming":
      return <span className="status-dot status-dot--running" aria-hidden="true" />;
    case "awaiting_approval":
      return (
        <span className="phase-glyph phase-glyph--approval" aria-hidden="true">
          <IconAlert size={12} />
        </span>
      );
    default: {
      const _exhaustive: never = phase;
      return _exhaustive;
    }
  }
}

function meterFillClass(percent: number): string {
  if (percent >= 95) return "pill-meter-fill is-danger";
  if (percent >= 80) return "pill-meter-fill is-warn";
  return "pill-meter-fill";
}

export function BottomStatusBar({
  phase,
  metrics,
  guardrails,
  autoApprove,
  onToggleAutoApprove,
}: BottomStatusBarProps): ReactElement {
  const [guardrailsOpen, setGuardrailsOpen] = useState(false);
  const [togglingAutoApprove, setTogglingAutoApprove] = useState(false);
  const guardrailsAnchorRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    function handleDocumentClick(event: MouseEvent): void {
      if (!(event.target instanceof Node)) return;
      if (guardrailsOpen && !guardrailsAnchorRef.current?.contains(event.target)) {
        setGuardrailsOpen(false);
      }
    }
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Escape") setGuardrailsOpen(false);
    }
    document.addEventListener("click", handleDocumentClick);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("click", handleDocumentClick);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [guardrailsOpen]);

  const costText = metrics.maxCost > 0
    ? `${formatCostUsd(metrics.cost)} / ${formatCostLimitUsd(metrics.maxCost)}`
    : formatCostUsd(metrics.cost);
  const turnsText = metrics.maxTurns > 0 ? `${metrics.nTurns}/${metrics.maxTurns}` : `${metrics.nTurns}`;
  const turnPct = metrics.maxTurns > 0 ? Math.min(100, Math.round((metrics.nTurns / metrics.maxTurns) * 100)) : 0;
  const costPct = metrics.maxCost > 0 ? Math.min(100, Math.round((metrics.cost / metrics.maxCost) * 100)) : 0;
  const guardrailsLabel = `${guardrails.active}/${guardrails.total} ativos`;
  const allGuardrailsActive = guardrails.active === guardrails.total;

  async function handleToggleAutoApprove(): Promise<void> {
    if (togglingAutoApprove) return;
    setTogglingAutoApprove(true);
    try {
      await onToggleAutoApprove();
    } finally {
      setTogglingAutoApprove(false);
    }
  }

  return (
    <footer className="bottom-status-bar" aria-label="Telemetria e status da sessão">
      <div className="bottom-bar-tags" data-testid="metrics-card">
        <span className="telemetry-pill mono" title="Interações na sessão">
          <span className="telemetry-pill-key">Msgs:</span> {metrics.interactions}
        </span>

        <span className="telemetry-pill mono" title="Turnos utilizados na sessão">
          <span className="telemetry-pill-key">Turns:</span> {turnsText}
          <span
            className="pill-meter"
            role="progressbar"
            aria-label="Progresso de turnos"
            aria-valuenow={turnPct}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <span className={meterFillClass(turnPct)} style={{ width: `${turnPct}%` }} />
          </span>
        </span>

        <span className="telemetry-pill mono" title="Custo acumulado na sessão">
          <span className="telemetry-pill-key">Cost:</span> {costText}
          <span
            className="pill-meter"
            role="progressbar"
            aria-label="Progresso de custo"
            aria-valuenow={costPct}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <span className={meterFillClass(costPct)} style={{ width: `${costPct}%` }} />
          </span>
        </span>

        <div className="popover-anchor" ref={guardrailsAnchorRef}>
          <button
            id="guardrails-pill"
            className="telemetry-pill telemetry-pill--interactive"
            type="button"
            aria-expanded={guardrailsOpen}
            data-testid="guardrails-pill"
            title="Ver detalhes dos guardrails"
            onClick={(event) => {
              event.stopPropagation();
              setGuardrailsOpen((prev) => !prev);
            }}
          >
            <IconShield
              size={13}
              className={allGuardrailsActive ? "guardrail-icon--ok" : "guardrail-icon--warn"}
            />
            <span id="guardrails-text">{guardrailsLabel}</span>
          </button>

          <div
            id="guardrails-popover"
            className="popover popover--up"
            role="region"
            aria-label="Detalhes dos guardrails"
            hidden={!guardrailsOpen}
          >
            <div className="popover-title">
              <IconShield size={13} />
              <span>Guardrails de segurança</span>
            </div>
            <ul id="guardrails-list" className="guardrails-list">
              {GUARDRAIL_KEYS.map((key) => {
                const isOn = guardrails.details[key];
                return (
                  <li key={key} className="guardrail-item">
                    <span className="guardrail-name">{key}</span>
                    <span className={`guardrail-state ${isOn ? "is-on" : "is-off"}`}>
                      {isOn ? <IconCheck size={12} /> : <IconClose size={12} />}
                      <span>{isOn ? "ativo" : "inativo"}</span>
                    </span>
                  </li>
                );
              })}
            </ul>
          </div>
        </div>

        <button
          id="auto-approve-toggle"
          className={`status-toggle-pill${autoApprove ? " is-active" : ""}`}
          type="button"
          aria-pressed={autoApprove}
          disabled={togglingAutoApprove}
          data-testid="auto-approve-toggle"
          title="Alternar modo Auto-Approve / Interactive na sessão"
          onClick={() => {
            void handleToggleAutoApprove();
          }}
        >
          {renderPhaseIndicator(phase)}
          <span className="status-toggle-phase mono">{phaseLabel(phase)}</span>
          <span className="status-toggle-mode">({autoApprove ? "Auto-Approve" : "Interactive"})</span>
        </button>
      </div>
    </footer>
  );
}
