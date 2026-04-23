import copy
import subprocess

from pathlib import Path


def _run_id_str(run_id: int) -> str:
    return f"{run_id:03d}"


def _deep_merge(base: dict, updates: dict) -> dict:
    """Recursively merge updates into base (non-destructive copy)."""
    result = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _run(cmd: list[str], log_path: Path) -> str:
    """Run a subprocess, redirect stdout+stderr to log_path, return file contents."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[orchestrator] running: {' '.join(cmd)}", flush=True)
    print(f"[orchestrator] log -> {log_path}", flush=True)
    with open(log_path, "w") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=fh)
    output = log_path.read_text()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}):\n{output[-3000:]}"
        )
    return output


def build_llm(provider: str, model: str, base_url: str):
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=0)
    elif provider == "llama_cpp":
        from langchain_openai import ChatOpenAI

        # llama.cpp server exposes an OpenAI-compatible endpoint
        return ChatOpenAI(
            model=model,
            base_url=f"{base_url}/v1",
            api_key="not-needed",
            temperature=0,
            max_tokens=8192,
        )
    elif provider == "claude_code":
        from tools.llm_claude_code import ClaudeCodeChatModel

        return ClaudeCodeChatModel(model=model)
    else:
        raise ValueError(f"Unknown llm_provider: {provider!r}")
