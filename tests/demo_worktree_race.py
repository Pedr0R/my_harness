import asyncio
import pathlib
import subprocess
import sys
import tempfile

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agent import Agent  # noqa: E402
from guardrails import GuardrailsConfig, build_guardrails  # noqa: E402
from providers.base import ModelResponse, ToolCall  # noqa: E402
from tools import TOOL_SCHEMAS, build_tools  # noqa: E402
from workspace import SubagentWorktree  # noqa: E402


class FakeWriterProvider:
    """Simula um modelo que chama write_file em shared.txt e opcionalmente falha depois."""

    def __init__(self, text: str, *, fail_after_write: bool = False) -> None:
        self.text = text
        self.fail_after_write = fail_after_write
        self.step = 0

    async def complete(self, messages, tools) -> ModelResponse:
        self.step += 1
        if self.step == 1:
            return ModelResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_write",
                        name="write_file",
                        args={"path": "shared.txt", "content": self.text},
                    )
                ],
                cost=0.0,
            )
        if self.fail_after_write:
            raise RuntimeError("Erro simulado no subagente A apos gravar no disco")
        return ModelResponse(content="concluido", cost=0.0)


def init_repo(path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "dev@example.com"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Dev"], cwd=path, check=True, capture_output=True)
    (path / "shared.txt").write_text("conteudo original\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=path, check=True, capture_output=True)


def make_agent(name: str, work_dir: pathlib.Path, provider: FakeWriterProvider, *, checkpointing: bool) -> Agent:
    return Agent(
        name=name,
        model=provider,
        guardrails=build_guardrails(GuardrailsConfig(root_dir=work_dir)),
        tools=build_tools(work_dir),
        tool_schemas=TOOL_SCHEMAS,
        checkpointing=checkpointing,
        workspace_dir=work_dir,
        auto_approve=True,
    )


async def cenario_sem_isolamento(repo: pathlib.Path) -> None:
    print("=== 1) SEM SubagentWorktree (race condition) ===")
    agent_a = make_agent(
        "subagent-A",
        repo,
        FakeWriterProvider("editado por A\n", fail_after_write=True),
        checkpointing=True,
    )
    agent_b = make_agent("subagent-B", repo, FakeWriterProvider("editado por B\n"), checkpointing=False)

    # A e B rodam no mesmo diretorio. Quando A falha, o rollback de A pode reverter tambem o trabalho de B.
    results = await asyncio.gather(
        agent_a.run("editar shared.txt"),
        agent_b.run("editar shared.txt"),
        return_exceptions=True,
    )
    print("Resultados:", results)
    print("shared.txt no repo pai:", repr((repo / "shared.txt").read_text(encoding="utf-8")))


async def cenario_com_worktree(repo: pathlib.Path) -> None:
    print("\n=== 2) COM SubagentWorktree (isolado) ===")
    a_wrote = asyncio.Event()
    b_wrote = asyncio.Event()

    async def subagent_a() -> str:
        try:
            async with SubagentWorktree(root_dir=repo) as wt:
                assert wt.path is not None
                agent_a = make_agent("subagent-A", wt.path, FakeWriterProvider("editado por A\n"), checkpointing=False)
                await agent_a.run("editar shared.txt")
                print(f"[A] gravou em {wt.path}: {(wt.path / 'shared.txt').read_text(encoding='utf-8').strip()!r}")
                a_wrote.set()
                await b_wrote.wait()
                raise RuntimeError("Subagente A falhou no meio da tarefa")
        except RuntimeError as exc:
            return f"abortado ({exc})"

    async def subagent_b() -> str:
        async with SubagentWorktree(root_dir=repo) as wt:
            assert wt.path is not None
            agent_b = make_agent("subagent-B", wt.path, FakeWriterProvider("editado por B\n"), checkpointing=False)
            await agent_b.run("editar shared.txt")
            print(f"[B] gravou em {wt.path}: {(wt.path / 'shared.txt').read_text(encoding='utf-8').strip()!r}")
            b_wrote.set()
            await a_wrote.wait()

            # Repo pai ainda intacto antes de apply_to_parent()
            print("[Pai antes do apply]:", repr((repo / "shared.txt").read_text(encoding="utf-8")))
            patch = wt.diff()
            print("[Patch de B]:\n" + patch.strip())

            res = wt.apply_to_parent()
            return f"ok={res.ok} ({res.message})"

    out_a, out_b = await asyncio.gather(subagent_a(), subagent_b())
    print("Subagente A:", out_a)
    print("Subagente B:", out_b)
    print("shared.txt no repo pai apos apply:", repr((repo / "shared.txt").read_text(encoding="utf-8")))

    wt_list = subprocess.run(["git", "worktree", "list"], cwd=repo, capture_output=True, text=True, check=True).stdout
    print("git worktree list final:\n" + wt_list.strip())


async def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)
        repo1 = base / "repo_sem_isolamento"
        repo2 = base / "repo_com_worktree"
        init_repo(repo1)
        init_repo(repo2)

        await cenario_sem_isolamento(repo1)
        await cenario_com_worktree(repo2)


if __name__ == "__main__":
    asyncio.run(main())
