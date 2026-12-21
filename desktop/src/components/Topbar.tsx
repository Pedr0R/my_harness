import { Fragment, useState } from "react";
import type { ReactElement } from "react";
import {
  PIPELINE_STAGES,
  type ExecutionPipelineState,
  type PipelineStageKey,
} from "../models/harnessTypes";
import { IconArrowRight, IconBolt, IconMenu } from "./Icons";
import { RigMascot } from "./RigMascot";

export interface TopbarProps {
  readonly version: string;
  readonly workspace: string;
  readonly pipeline: ExecutionPipelineState;
  readonly isBusy: boolean;
  readonly isDesktop: boolean;
  readonly onOpenSidebar: () => void;
  readonly onSwitchWorkspace: (workspace: string) => Promise<void>;
}

function renderStageContent(stage: PipelineStageKey, activeToolName: string | null): ReactElement {
  switch (stage) {
    case "prompt":
      return <span>User: Prompt</span>;
    case "thought":
      return <span>Thought</span>;
    case "tool":
      return (
        <>
          <IconBolt size={12} />
          <span>{activeToolName ? `Tool: ${activeToolName}` : "Tool"}</span>
        </>
      );
    case "verification":
      return <span>Verification</span>;
    case "completed":
      return <span>Completed</span>;
    default: {
      const _exhaustive: never = stage;
      return _exhaustive;
    }
  }
}

export function Topbar({
  version,
  workspace,
  pipeline,
  isBusy,
  isDesktop,
  onOpenSidebar,
  onSwitchWorkspace,
}: TopbarProps): ReactElement {
  const [pickingWorkspace, setPickingWorkspace] = useState(false);

  const versionLabel = version.startsWith("v") ? version : `v${version}`;
  const workspaceLabel = workspace || "Carregando workspace...";
  const activeStageIndex = PIPELINE_STAGES.indexOf(pipeline.activeStage);

  async function handlePickWorkspace(): Promise<void> {
    const bridge = window.myhnsDesktop;
    if (!bridge || pickingWorkspace || isBusy) return;
    setPickingWorkspace(true);
    try {
      const folder = await bridge.selectWorkspaceFolder();
      if (folder) await onSwitchWorkspace(folder);
    } finally {
      setPickingWorkspace(false);
    }
  }

  return (
    <header className="topbar" aria-label="Cabeçalho global do workbench">
      <div className="topbar-left">
        <button
          id="sidebar-toggle-btn"
          className="icon-btn sidebar-toggle-btn"
          type="button"
          aria-label="Abrir barra lateral"
          data-testid="sidebar-toggle"
          onClick={onOpenSidebar}
        >
          <IconMenu size={16} />
        </button>

        <RigMascot variant="header" />

        <div className="topbar-brand-copy">
          <div className="topbar-brand-row">
            <span className="topbar-brand-title">my-harness</span>
            <span id="version-badge" className="topbar-brand-sub mono">
              {versionLabel} · AGENT HARNESS
            </span>
            {isDesktop ? (
              <span className="desktop-badge" data-testid="desktop-badge">
                Desktop
              </span>
            ) : null}
          </div>
          <div className="topbar-workspace-row" id="workspace-pill" title={workspaceLabel}>
            <span id="workspace-path" className="topbar-workspace-path mono">
              {workspaceLabel}
            </span>
            {isDesktop ? (
              <button
                type="button"
                className="workspace-pick-btn"
                data-testid="workspace-pick-btn"
                disabled={isBusy || pickingWorkspace}
                title="Selecionar pasta do workspace"
                onClick={() => {
                  void handlePickWorkspace();
                }}
              >
                Trocar
              </button>
            ) : null}
          </div>
        </div>
      </div>

      <nav className="pipeline-stepper" aria-label="Pipeline de execução">
        {PIPELINE_STAGES.map((stage, index) => {
          const isActive = stage === pipeline.activeStage;
          const isDone = !isActive && (index < activeStageIndex || pipeline.activeStage === "completed");
          const nodeClass = `pipeline-node${isActive ? " is-active" : isDone ? " is-done" : ""}`;
          return (
            <Fragment key={stage}>
              {index > 0 ? (
                <span
                  className={`pipeline-arrow${index <= activeStageIndex ? " is-lit" : ""}`}
                  aria-hidden="true"
                >
                  <IconArrowRight size={11} />
                </span>
              ) : null}
              <span className={nodeClass} aria-current={isActive ? "step" : undefined}>
                {renderStageContent(stage, pipeline.activeToolName)}
              </span>
            </Fragment>
          );
        })}
      </nav>
    </header>
  );
}
