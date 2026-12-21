import { useEffect, useRef } from "react";
import type { FormEvent, KeyboardEvent, ReactElement } from "react";
import { WEB_THEMES, type ToastKind, type WebTheme } from "../models/harnessTypes";

const MAX_TEXTAREA_HEIGHT_PX = 180;
const THEME_COMMAND_RE = /^\/theme\s+([a-z0-9_-]+)$/i;

function isWebTheme(value: string): value is WebTheme {
  return WEB_THEMES.some((theme) => theme === value);
}

export interface ComposerProps {
  readonly value: string;
  readonly onChange: (value: string) => void;
  readonly isStreaming: boolean;
  readonly hasPendingApproval: boolean;
  readonly focusSignal: number;
  readonly onSendMessage: (message: string) => Promise<void>;
  readonly onRequestUndo: () => void;
  readonly onUpdateTheme: (theme: WebTheme) => Promise<void>;
  readonly onNotify: (title: string, detail: string, kind: ToastKind) => void;
}

export function Composer({
  value,
  onChange,
  isStreaming,
  hasPendingApproval,
  focusSignal,
  onSendMessage,
  onRequestUndo,
  onUpdateTheme,
  onNotify,
}: ComposerProps): ReactElement {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const inputBlocked = isStreaming || hasPendingApproval;

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) {
      return;
    }
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_TEXTAREA_HEIGHT_PX)}px`;
  }, [value]);

  useEffect(() => {
    if (focusSignal > 0) {
      textareaRef.current?.focus();
    }
  }, [focusSignal]);

  function submitCurrentValue(): void {
    const trimmed = value.trim();
    if (!trimmed || inputBlocked) {
      return;
    }

    if (trimmed === "/undo") {
      onChange("");
      onRequestUndo();
      return;
    }

    const themeMatch = trimmed.match(THEME_COMMAND_RE);
    if (themeMatch?.[1]) {
      const targetTheme = themeMatch[1].toLowerCase();
      onChange("");
      if (isWebTheme(targetTheme)) {
        void onUpdateTheme(targetTheme);
      } else {
        onNotify("Tema inválido", `Use: ${WEB_THEMES.join(", ")}`, "warning");
      }
      return;
    }

    onChange("");
    void onSendMessage(trimmed);
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    submitCurrentValue();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>): void {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitCurrentValue();
    }
  }

  const statusHint = hasPendingApproval
    ? "Aguardando aprovação humana…"
    : isStreaming
      ? "Agente em execução…"
      : "";

  return (
    <footer className="composer-footer">
      <form id="chat-form" className="composer-box" onSubmit={handleSubmit}>
        <span className="composer-prompt mono" aria-hidden="true">❯</span>
        <textarea
          ref={textareaRef}
          id="chat-input"
          className="composer-input"
          rows={1}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Envie uma tarefa ao agente… (ou /undo, /theme dark|light|colorblind)"
          data-testid="chat-input"
          aria-label="Mensagem para o agente"
        />
        <button
          id="send-btn"
          className="btn btn-primary composer-send"
          type="submit"
          disabled={inputBlocked}
          data-testid="send-btn"
        >
          Enviar
        </button>
      </form>
      <div className="composer-hint">
        <span>
          <kbd>Enter</kbd> enviar · <kbd>Shift</kbd>+<kbd>Enter</kbd> nova linha
        </span>
        <span id="stream-status-hint" className="mono">
          {statusHint}
        </span>
      </div>
    </footer>
  );
}
