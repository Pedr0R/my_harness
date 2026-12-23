import { useEffect, useMemo, useState } from "react";
import type { ReactElement } from "react";
import type {
  HistoryEntry, LiveAssistantTurn,
  ToolCallRecord, WorkspaceTreeNode, WorkspaceTreeSnapshot,
} from "../models/harnessTypes";
import { formatDurationMs, summarizeToolArgs } from "../services/diffFormatter";
import {
  IconChevronDown, IconChevronRight, IconClose, IconEdit, IconFile,
  IconFolder, IconFolderOpen, IconLayers, IconRefresh, IconSearch,
  IconTerminal, IconWrench,
} from "./Icons";

export interface RightInspectorProps {
  readonly isOpen: boolean;
  readonly workspaceTree: WorkspaceTreeSnapshot | null;
  readonly tools: readonly string[];
  readonly activeToolName: string | null;
  readonly history: readonly HistoryEntry[];
  readonly liveTurn: LiveAssistantTurn | null;
  readonly onCloseMobile: () => void;
  readonly onRefreshWorkspaceTree: () => void | Promise<void>;
  readonly onInsertFilePath: (relativePath: string) => void;
}

type FileChangeBadge = "novo" | "editado";
const PRIORITY_TOOLS: readonly string[] = [
  "write_file", "search_replace", "apply_patch", "bash",
  "read_file", "grep", "list_dir", "find_files", "spawn_subagent",
];

function normalizePath(raw: string): string { return raw.replace(/\\/g, "/").replace(/^\.\//, "").trim(); }

function extractToolFilePath(tool: ToolCallRecord): string | null {
  if (typeof tool.toolArgs.path === "string" && tool.toolArgs.path.trim().length > 0) return normalizePath(tool.toolArgs.path);
  if (tool.toolName === "apply_patch" && typeof tool.toolArgs.patch === "string") {
    const match = tool.toolArgs.patch.match(/^\+\+\+\s+(?:b\/)?(.+)$/m);
    if (match?.[1]) return normalizePath(match[1]);
  }
  return null;
}

function collectSessionTools(history: readonly HistoryEntry[], liveTurn: LiveAssistantTurn | null): readonly ToolCallRecord[] {
  const list: ToolCallRecord[] = [];
  for (const entry of history) if (entry.speaker === "agent") list.push(...entry.toolCalls);
  if (liveTurn) for (const seg of liveTurn.segments) if (seg.kind === "tool") list.push(seg.tool);
  return list;
}

function buildModifiedFiles(tools: readonly ToolCallRecord[]): ReadonlyMap<string, FileChangeBadge> {
  const map = new Map<string, FileChangeBadge>();
  for (const tool of tools) {
    if (tool.status === "failed") continue;
    const relPath = extractToolFilePath(tool);
    if (!relPath) continue;
    if (tool.toolName === "write_file") map.set(relPath, "novo");
    else if ((tool.toolName === "search_replace" || tool.toolName === "apply_patch") && !map.has(relPath)) {
      map.set(relPath, "editado");
    }
  }
  return map;
}

function sortToolsForDisplay(tools: readonly string[]): readonly string[] {
  const rank = new Map(PRIORITY_TOOLS.map((name, idx) => [name, idx]));
  return [...tools].sort((a, b) => {
    const ra = rank.get(a);
    const rb = rank.get(b);
    if (ra !== undefined && rb !== undefined) return ra - rb;
    if (ra !== undefined) return -1;
    if (rb !== undefined) return 1;
    return a.localeCompare(b);
  });
}

function renderToolIcon(name: string): ReactElement {
  if (name === "bash") return <IconTerminal size={13} />;
  if (name === "write_file" || name === "search_replace" || name === "apply_patch") return <IconEdit size={13} />;
  if (name === "read_file" || name === "list_dir" || name === "find_files") return <IconFile size={13} />;
  if (name === "grep") return <IconSearch size={13} />;
  if (name === "spawn_subagent") return <IconLayers size={13} />;
  return <IconWrench size={13} />;
}

function isDirExpanded(path: string, depth: number, toggledDirs: ReadonlySet<string>): boolean {
  const expandedByDefault = depth === 0;
  return toggledDirs.has(path) ? !expandedByDefault : expandedByDefault;
}

function renderTreeNodes(
  nodes: readonly WorkspaceTreeNode[], depth: number, toggledDirs: ReadonlySet<string>,
  modifiedFiles: ReadonlyMap<string, FileChangeBadge>, onToggleDir: (path: string) => void,
  onInsertFilePath: (path: string) => void,
): ReactElement[] {
  return nodes.map((node) => {
    const normalized = normalizePath(node.path);
    const paddingLeft = 8 + depth * 14;
    if (node.kind === "dir") {
      const isExpanded = isDirExpanded(node.path, depth, toggledDirs);
      return (
        <div key={node.path} className="tree-branch">
          <button type="button" className="tree-row tree-row--dir" style={{ paddingLeft }} aria-expanded={isExpanded} onClick={() => onToggleDir(node.path)}>
            <span className="tree-chevron" aria-hidden="true">{isExpanded ? <IconChevronDown size={11} /> : <IconChevronRight size={11} />}</span>
            <span className="tree-icon" aria-hidden="true">{isExpanded ? <IconFolderOpen size={13} /> : <IconFolder size={13} />}</span>
            <span className="tree-name mono">{node.name}</span>
          </button>
          {isExpanded && node.children.length > 0 ? (
            <div className="tree-children">
              {renderTreeNodes(node.children, depth + 1, toggledDirs, modifiedFiles, onToggleDir, onInsertFilePath)}
            </div>
          ) : null}
        </div>
      );
    }
    const badge = modifiedFiles.get(normalized);
    return (
      <button key={node.path} type="button" className={`tree-row tree-row--file${badge ? ` is-${badge}` : ""}`} style={{ paddingLeft }} title={`Inserir ${normalized} no prompt`} onClick={() => onInsertFilePath(normalized)}>
        <span className="tree-icon" aria-hidden="true"><IconFile size={13} /></span>
        <span className="tree-name mono">{node.name}</span>
        {badge ? <span className={`tree-badge tree-badge--${badge}`}>{badge}</span> : null}
      </button>
    );
  });
}

export function RightInspector({
  isOpen, workspaceTree, tools, activeToolName, history, liveTurn,
  onCloseMobile, onRefreshWorkspaceTree, onInsertFilePath,
}: RightInspectorProps): ReactElement {
  const [toggledDirs, setToggledDirs] = useState<ReadonlySet<string>>(() => new Set());
  const [refreshing, setRefreshing] = useState(false);
  const workspaceKey = workspaceTree?.workspace ?? "";

  useEffect(() => { setToggledDirs(new Set()); }, [workspaceKey]);

  const sessionTools = useMemo(() => collectSessionTools(history, liveTurn), [history, liveTurn]);
  const modifiedFiles = useMemo(() => buildModifiedFiles(sessionTools), [sessionTools]);
  const orderedTools = useMemo(() => sortToolsForDisplay(tools), [tools]);

  function handleToggleDir(dirPath: string): void {
    setToggledDirs((prev) => {
      const next = new Set(prev);
      if (next.has(dirPath)) next.delete(dirPath); else next.add(dirPath);
      return next;
    });
  }

  async function handleRefresh(): Promise<void> {
    if (refreshing) return;
    setRefreshing(true);
    try { await onRefreshWorkspaceTree(); } finally { setRefreshing(false); }
  }

  return (
    <aside id="right-inspector" className={`right-inspector${isOpen ? " is-open" : ""}`} aria-label="Workspace, ferramentas e histórico">
      <div className="inspector-mobile-header">
        <span className="section-title">Inspetor</span>
        <button className="icon-btn inspector-close-btn" type="button" aria-label="Fechar inspetor" onClick={onCloseMobile}><IconClose size={14} /></button>
      </div>

      <section className="inspector-section" aria-label="Arquivos do workspace">
        <div className="section-header">
          <h2 className="section-title">Workspace &amp; Arquivos</h2>
          <button type="button" className="inspector-icon-action" disabled={refreshing} title="Atualizar árvore de arquivos" aria-label="Atualizar árvore de arquivos" onClick={() => { void handleRefresh(); }}><IconRefresh size={13} /></button>
        </div>
        <div className="workspace-tree-card">
          <div className="tree-root-header mono" title={workspaceTree?.workspace ?? ""}>
            <IconFolderOpen size={13} className="tree-root-icon" />
            <span className="tree-root-name">{workspaceTree?.rootName || "workspace"}</span>
          </div>
          <div className="tree-scroll">
            {workspaceTree && workspaceTree.entries.length > 0
              ? renderTreeNodes(workspaceTree.entries, 0, toggledDirs, modifiedFiles, handleToggleDir, onInsertFilePath)
              : <div className="inspector-empty">Nenhum arquivo listado</div>}
          </div>
        </div>
      </section>

      <section className="inspector-section" aria-label="Ferramentas acopladas">
        <div className="section-header"><h2 className="section-title">Ferramentas Acopladas</h2><span className="section-meta">{orderedTools.length}</span></div>
        <div className="coupled-tools-list">
          {orderedTools.length === 0 ? <div className="inspector-empty">Carregando ferramentas...</div> : orderedTools.map((toolName) => {
            const isActive = activeToolName === toolName;
            return (
              <div key={toolName} className={`coupled-tool-row${isActive ? " is-active" : ""}`}>
                <span className="coupled-tool-glyph" aria-hidden="true">{renderToolIcon(toolName)}</span>
                <span className="coupled-tool-name mono">{toolName}</span>
                <span className={`coupled-tool-badge${isActive ? " is-active" : " is-ready"}`}>{isActive ? "active" : "ready"}</span>
              </div>
            );
          })}
        </div>
      </section>

      <section className="inspector-section inspector-section--grow" aria-label="Histórico de ações">
        <div className="section-header"><h2 className="section-title">Histórico de Ações</h2><span className="section-meta">{sessionTools.length}</span></div>
        <div className="action-history-list">
          {sessionTools.length === 0 ? <div className="inspector-empty">Nenhuma ferramenta executada ainda</div> : sessionTools.map((tool, index) => {
            const shortArg = summarizeToolArgs(tool.toolName, tool.toolArgs);
            const label = shortArg ? `${tool.toolName} ${shortArg}` : tool.toolName;
            const durationText = formatDurationMs(tool.durationMs) ?? (tool.status === "running" ? "..." : "-");
            const dotClass = tool.status === "running" ? "status-dot--running" : tool.status === "failed" ? "status-dot--error" : "status-dot--ok";
            return (
              <div key={`${tool.toolCallId || tool.toolName}_${index}`} className="action-history-row" title={label}>
                <span className={`status-dot ${dotClass}`} aria-hidden="true" />
                <span className="action-history-label mono">{label}</span>
                <span className="action-history-dur mono">{durationText}</span>
              </div>
            );
          })}
        </div>
      </section>
    </aside>
  );
}
