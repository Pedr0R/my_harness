import { useEffect, useRef } from "react";
import type { FormEvent, KeyboardEvent, ReactElement } from "react";
import { WEB_THEMES, type ToastKind, type WebTheme } from "../models/harnessTypes";
import { IconBolt, IconSend, IconStop, IconTerminal, IconUndo } from "./Icons";

const MAX_TEXTAREA_HEIGHT_PX = 160;
const THEME_COMMAND_RE = /^\/theme\s+([a-z0-9_-]+)$/i;

type QuickActionIcon = "bolt" | "terminal";

interface QuickPromptAction {
  readonly label: string;
  readonly icon: QuickActionIcon;
  readonly prompt: string;
}

const QUICK_ACTIONS: readonly QuickPromptAction[] = [
  {
    label: "Rodar testes",
    icon: "bolt",
    prompt: "Execute a suíte de testes do projeto e me informe se há falhas.",
  },
  {
    label: "Git status",
    icon: "terminal",
    prompt: "Verifique o git status e explique as alterações pendentes no workspace.",
  },
];

function renderQuickActionIcon(icon: QuickActionIcon): ReactElement {
  switch (icon) {
    case "bolt":
      return <IconBolt size={12} />;
    case "terminal":
      return <IconTerminal size={12} />;
    default: {
      const _exhaustive: never = icon;
      return _exhaustive;
    }
  }
}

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
  readonly onStopStreaming: () => void | Promise<void>;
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
  onStopStreaming,
  onRequestUndo,
  onUpdateTheme,
  onNotify,
}: ComposerProps): ReactElement {
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const inputBlocked = isStreaming || hasPendingApproval;

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_TEXTAREA_HEIGHT_PX)}px`;
  }, [value]);

  useEffect(() => {
    if (focusSignal > 0) textareaRef.current?.focus();
  }, [focusSignal]);

  function submitCurrentValue(): void {
    const trimmed = value.trim();
    if (!trimmed || inputBlocked) return;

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

  function fillQuickPrompt(prompt: string): void {
    onChange(prompt);
    textareaRef.current?.focus();
  }

  const statusHint = hasPendingApproval
    ? "Aguardando aprovação humana..."
    : isStreaming
      ? "Agente em execução..."
      : "";

  return (
    <footer className="composer-footer">
      <form id="chat-form" className="composer-card" onSubmit={handleSubmit}>
        <textarea
          ref={textareaRef}
          id="chat-input"
          className="composer-input"
          rows={1}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Envie uma tarefa ao agente... (/undo, /theme dark|light|colorblind)"
          data-testid="chat-input"
          aria-label="Mensagem para o agente"
        />

        <div className="composer-toolbar">
          <div className="composer-chips">
            <button
              type="button"
              className="composer-chip mono"
              disabled={isStreaming}
              title="Reverter última alteração (/undo)"
              onClick={onRequestUndo}
            >
              <IconUndo size={12} />
              <span>/undo</span>
            </button>
            {QUICK_ACTIONS.map((action) => (
              <button
                key={action.label}
                type="button"
                className="composer-chip"
                disabled={inputBlocked}
                onClick={() => fillQuickPrompt(action.prompt)}
              >
                {renderQuickActionIcon(action.icon)}
                <span>{action.label}</span>
              </button>
            ))}
          </div>

          <div className="composer-actions">
            {isStreaming ? (
              <button
                id="stop-btn"
                className="btn btn-danger btn-sm composer-stop"
                type="button"
                data-testid="stop-btn"
                onClick={() => {
                  void onStopStreaming();
                }}
              >
                <IconStop size={12} />
                <span>Interromper</span>
              </button>
            ) : null}

            <button
              id="send-btn"
              className="btn btn-primary btn-sm composer-send"
              type="submit"
              disabled={inputBlocked}
              data-testid="send-btn"
            >
              <IconSend size={13} />
              <span>Enviar</span>
            </button>
          </div>
        </div>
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
