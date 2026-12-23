import { useEffect, useState } from "react";
import type { ReactElement } from "react";
import {
  DEFAULT_AGENT_NAME,
  type ApprovalAction,
  type PendingApproval,
} from "../models/harnessTypes";
import { classifyDiffLines } from "../services/diffFormatter";
import { IconAlert, IconCheck, IconClose } from "./Icons";

export interface HitlBannerProps {
  readonly pendingApproval: PendingApproval | null;
  readonly submitting: boolean;
  readonly onSubmitDecision: (action: ApprovalAction, reason?: string) => Promise<void>;
}

function renderApprovalPreview(approval: PendingApproval): ReactElement {
  switch (approval.previewKind) {
    case "diff": {
      const diffSource =
        approval.previewText.trim().length > 0
          ? approval.previewText
          : typeof approval.toolArgs.patch === "string"
            ? approval.toolArgs.patch
            : JSON.stringify(approval.toolArgs, null, 2);
      const lines = classifyDiffLines(diffSource);
      return (
        <div className="diff-view">
          {lines.map((line, idx) => (
            <div key={idx} className={`diff-line diff-${line.kind}`}>
              {line.text || " "}
            </div>
          ))}
        </div>
      );
    }

    case "command": {
      const cmd =
        approval.previewText ||
        (typeof approval.toolArgs.cmd === "string" ? approval.toolArgs.cmd : "");
      return (
        <pre className="hitl-command-pre">
          <span className="hitl-command-prefix">$ </span>
          {cmd}
        </pre>
      );
    }

    case "json": {
      const body =
        approval.previewText.trim().length > 0
          ? approval.previewText
          : JSON.stringify(approval.toolArgs, null, 2);
      return <pre className="tool-code-pre">{body}</pre>;
    }

    default: {
      const _exhaustive: never = approval.previewKind;
      return _exhaustive;
    }
  }
}

export function HitlBanner({
  pendingApproval,
  submitting,
  onSubmitDecision,
}: HitlBannerProps): ReactElement | null {
  const [reason, setReason] = useState("");

  useEffect(() => {
    setReason("");
  }, [pendingApproval?.approvalId]);

  if (!pendingApproval) {
    return null;
  }

  const showAgentBadge = Boolean(
    pendingApproval.agentName && pendingApproval.agentName !== DEFAULT_AGENT_NAME,
  );

  function handleAction(action: ApprovalAction): void {
    const trimmedReason = reason.trim();
    const rejectReason = action === "reject" && trimmedReason.length > 0 ? trimmedReason : undefined;
    void onSubmitDecision(action, rejectReason);
  }

  return (
    <section id="hitl-container" className="hitl-container" aria-label="Confirmação humana necessária">
      <div className="hitl-card" data-testid="hitl-card" role="alertdialog" aria-labelledby="hitl-title">
        <div className="hitl-header">
          <div className="hitl-badge" id="hitl-title">
            <IconAlert size={14} />
            <span>Confirmação humana necessária</span>
          </div>
          <div className="hitl-meta">
            <span id="hitl-tool-name" className="hitl-tool-pill mono">
              {pendingApproval.toolName || "tool"}
            </span>
            {showAgentBadge ? (
              <span id="hitl-agent-badge" className="subagent-badge mono">
                {pendingApproval.agentName}
              </span>
            ) : null}
            {pendingApproval.suggestedRule ? (
              <span id="hitl-rule-badge" className="rule-badge mono">
                {pendingApproval.suggestedRule}
              </span>
            ) : null}
          </div>
        </div>

        <div id="hitl-preview" className="hitl-preview">
          {renderApprovalPreview(pendingApproval)}
        </div>

        <div className="hitl-footer">
          <input
            id="hitl-reason-input"
            className="field-control hitl-reason-input"
            type="text"
            placeholder="Motivo da recusa (opcional, enviado ao agente se recusar)"
            data-testid="hitl-reason-input"
            aria-label="Motivo da recusa"
            value={reason}
            disabled={submitting}
            onChange={(event) => setReason(event.target.value)}
          />
          <div className="hitl-actions">
            <button
              id="hitl-approve-btn"
              className="btn btn-success"
              type="button"
              disabled={submitting}
              data-testid="hitl-approve-btn"
              onClick={() => handleAction("approve")}
            >
              <IconCheck size={13} />
              <span>Aprovar</span>
            </button>
            <button
              id="hitl-reject-btn"
              className="btn btn-danger"
              type="button"
              disabled={submitting}
              data-testid="hitl-reject-btn"
              onClick={() => handleAction("reject")}
            >
              <IconClose size={13} />
              <span>Recusar</span>
            </button>
            <button
              id="hitl-approve-all-btn"
              className="btn btn-warning"
              type="button"
              disabled={submitting}
              data-testid="hitl-approve-all-btn"
              onClick={() => handleAction("approve_all")}
            >
              <IconAlert size={13} />
              <span>Aprovar todas na sessão</span>
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
