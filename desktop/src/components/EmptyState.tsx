import type { ReactElement } from "react";
import { RigMascot } from "./RigMascot";

interface StarterPrompt {
  readonly label: string;
  readonly prompt: string;
}

const STARTER_PROMPTS: readonly StarterPrompt[] = [
  {
    label: "Explorar arquitetura do repo",
    prompt: "Faça um resumo da arquitetura deste repositório e liste os principais módulos.",
  },
  {
    label: "Rodar testes do projeto",
    prompt: "Execute a suíte de testes do projeto e me informe se há falhas.",
  },
  {
    label: "Inspecionar git status",
    prompt: "Verifique o git status e explique as alterações pendentes no workspace.",
  },
  {
    label: "Buscar TODOs e melhorias",
    prompt: "Procure por TODOs ou pontos de melhoria no código.",
  },
];

export interface EmptyStateProps {
  readonly version: string;
  readonly onSelectStarterPrompt: (prompt: string) => void;
}

export function EmptyState({
  version,
  onSelectStarterPrompt,
}: EmptyStateProps): ReactElement {
  const versionText = version.startsWith("v") ? version : `v${version}`;

  return (
    <section id="empty-state" className="empty-state" data-testid="empty-state">
      <div className="empty-card">
        <RigMascot variant="hero" />
        <h1 className="empty-title">
          my-harness
          <span id="empty-version" className="version-badge">
            {versionText}
          </span>
        </h1>
        <p className="empty-subtitle">
          SWE-Agent local com ferramentas de arquivo, shell, diffs, Git checkpoints e aprovação humana.
        </p>
        <div className="starter-chips" aria-label="Sugestões rápidas">
          {STARTER_PROMPTS.map((item) => (
            <button
              key={item.label}
              type="button"
              className="starter-chip"
              onClick={() => onSelectStarterPrompt(item.prompt)}
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
