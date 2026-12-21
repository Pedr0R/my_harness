import { useEffect, useRef } from "react";
import type { MouseEvent, ReactElement } from "react";
import {
  DEFAULT_AGENT_NAME,
  type HistoryEntry,
  type LiveAssistantTurn,
  type LiveTurnSegment,
  type ToastKind,
} from "../models/harnessTypes";
import { renderMarkdownHtml } from "../services/markdownRenderer";
import { ToolCallCard } from "./ToolCallCard";

const NEAR_BOTTOM_THRESHOLD_PX = 120;

export interface ChatTimelineProps {
  readonly history: readonly HistoryEntry[];
  readonly liveTurn: LiveAssistantTurn | null;
  readonly hasPendingApproval: boolean;
  readonly emptyState: ReactElement;
  readonly onNotify: (title: string, detail: string, kind?: ToastKind) => void;
}

function formatAssistantTitle(agentName: string): string {
  if (agentName && agentName !== DEFAULT_AGENT_NAME) {
    return `myhns · ${agentName}`;
  }
  return "myhns";
}

function renderLiveSegment(segment: LiveTurnSegment): ReactElement {
  switch (segment.kind) {
    case "markdown":
      return (
        <div
          key={segment.id}
          className="md-body"
          dangerouslySetInnerHTML={{ __html: renderMarkdownHtml(segment.text) }}
        />
      );
    case "tool":
      return <ToolCallCard key={segment.id} tool={segment.tool} />;
    case "error":
      return (
        <div key={segment.id} className="inline-error-callout">
          ✕ {segment.message}
        </div>
      );
    default: {
      const _exhaustive: never = segment;
      return _exhaustive;
    }
  }
}

async function copyTextToClipboard(text: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  try {
    textarea.select();
    const copied = document.execCommand("copy");
    if (!copied) {
      throw new Error("Falha ao copiar conteúdo para a área de transferência.");
    }
  } finally {
    textarea.remove();
  }
}

export function ChatTimeline({
  history,
  liveTurn,
  hasPendingApproval,
  emptyState,
  onNotify,
}: ChatTimelineProps): ReactElement {
  const scrollContainerRef = useRef<HTMLElement | null>(null);
  const nearBottomRef = useRef<boolean>(true);
  const prevHistoryLengthRef = useRef<number>(history.length);
  const prevLiveTurnIdRef = useRef<string | null>(liveTurn?.id ?? null);

  function handleScroll(): void {
    const el = scrollContainerRef.current;
    if (!el) return;
    nearBottomRef.current =
      el.scrollHeight - el.scrollTop - el.clientHeight < NEAR_BOTTOM_THRESHOLD_PX;
  }

  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;

    const historyChanged = history.length !== prevHistoryLengthRef.current;
    const liveTurnStarted = liveTurn !== null && liveTurn.id !== prevLiveTurnIdRef.current;

    prevHistoryLengthRef.current = history.length;
    prevLiveTurnIdRef.current = liveTurn?.id ?? null;

    if (historyChanged || liveTurnStarted || nearBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [history, liveTurn, hasPendingApproval]);

  function handleMessagesClick(event: MouseEvent<HTMLDivElement>): void {
    const target = event.target;
    if (!(target instanceof Element)) {
      return;
    }

    const copyBtn = target.closest(".code-copy-btn");
    if (copyBtn instanceof HTMLButtonElement) {
      const encoded = copyBtn.dataset.copyRaw ?? "";
      let decoded = encoded;
      try {
        decoded = decodeURIComponent(encoded);
      } catch {
        decoded = encoded;
      }
      void copyTextToClipboard(decoded)
        .then(() => {
          const prevLabel = copyBtn.textContent ?? "Copiar";
          copyBtn.textContent = "Copiado ✓";
          window.setTimeout(() => {
            copyBtn.textContent = prevLabel;
          }, 1500);
        })
        .catch(() => {
          onNotify("Não foi possível copiar", "Copie o trecho manualmente.", "warning");
        });
      return;
    }

    const anchor = target.closest("a[href]");
    if (anchor instanceof HTMLAnchorElement && window.myhnsDesktop?.openExternal) {
      event.preventDefault();
      void window.myhnsDesktop.openExternal(anchor.href);
    }
  }

  const isEmpty = history.length === 0 && liveTurn === null;

  return (
    <main
      ref={scrollContainerRef}
      id="chat-scroll"
      className="chat-canvas"
      aria-label="Conversa com o agente"
      onScroll={handleScroll}
    >
      {isEmpty ? emptyState : null}

      <div
        id="messages-container"
        className="messages-container"
        data-testid="messages-container"
        aria-live="polite"
        onClick={handleMessagesClick}
      >
        {history.map((entry, index) =>
          entry.speaker === "user" ? (
            <article key={`user_${index}_${entry.timestamp}`} className="msg-user">
              <div className="msg-user-label">❯ você</div>
              <div>{entry.text}</div>
            </article>
          ) : (
            <article key={`agent_${index}_${entry.timestamp}`} className="msg-assistant">
              <div className="msg-assistant-header">
                <div className="msg-assistant-title">
                  <span className="brand-glyph" aria-hidden="true">◈</span>
                  <span>{formatAssistantTitle(entry.agentName)}</span>
                </div>
              </div>
              <div className="msg-timeline">
                {entry.toolCalls.map((tool, toolIndex) => (
                  <ToolCallCard key={`${tool.toolCallId || tool.toolName}_${toolIndex}`} tool={tool} />
                ))}
                {entry.text ? (
                  <div
                    className="md-body"
                    dangerouslySetInnerHTML={{ __html: renderMarkdownHtml(entry.text) }}
                  />
                ) : null}
              </div>
            </article>
          ),
        )}

        {liveTurn ? (
          <>
            <article className="msg-user">
              <div className="msg-user-label">❯ você</div>
              <div>{liveTurn.userPrompt}</div>
            </article>
            <article className="msg-assistant">
              <div className="msg-assistant-header">
                <div className="msg-assistant-title">
                  <span className="brand-glyph" aria-hidden="true">◈</span>
                  <span>{formatAssistantTitle(liveTurn.agentName)}</span>
                </div>
              </div>
              <div className="msg-timeline">
                {liveTurn.segments.map(renderLiveSegment)}
                {liveTurn.thinkingLabel ? (
                  <div className="thinking-indicator">
                    <span className="thinking-dots" aria-hidden="true">
                      <span />
                      <span />
                      <span />
                    </span>
                    <span>{liveTurn.thinkingLabel}</span>
                  </div>
                ) : null}
              </div>
              {liveTurn.footer ? <div className="msg-turn-footer">{liveTurn.footer}</div> : null}
            </article>
          </>
        ) : null}
      </div>
    </main>
  );
}
