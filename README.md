# RovoDev

Interactive, sandboxed Reinforcement Learning environment for the **RovoDev** autonomous developer agent. Built with Gymnasium and Ollama.

## Architecture

| Component  | File        | Role |
|------------|-------------|------|
| Environment | `env.py`   | Gymnasium `BashSandboxEnv` — subprocess sandbox with reward/verification |
| Agent      | `agent.py`  | Ollama-powered agent with tool calling + regex fallback |
| CLI        | `cli.py`    | Cloud-code style REPL with slash commands |
| Config     | `pyproject.toml` | `uv`-managed project dependencies |

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai) with a model pulled (e.g. `gemma3:4b`, `deepseek-r1:8b`, etc.)
- Docker (optional, for containerised runs)

```bash
ollama pull gemma3:4b
```

## Usage

```bash
uv sync
uv run python cli.py
```

On first run you'll be prompted to pick a model. After that the selection is saved to `.rovodev_config` and loaded automatically on subsequent runs.

## CLI Commands

| Input | Action |
|-------|--------|
| `<Enter>` | Run next autonomous step |
| `/model` | Change model |
| `/manual <cmd>` | Run a shell command in the sandbox |
| `/reset` | Reset environment |
| `/help` | Show help |
| `/exit` | Quit |
| *any text* | Send as a natural language query to the agent |

## How It Works

1. The environment creates a mock project repository inside `./sandbox/` with source code, configs, and a log file containing a hidden verification token (`SUCCESS_TOKEN_123`).
2. Each shell command costs **-1.0 reward**.
3. The episode terminates with **+100.0 reward** when the token appears in command output.
4. The agent uses an Ollama-hosted model to reason about the codebase and issue commands.
5. Models that support function calling use the `run_shell` tool directly. Models that don't fall back to regex extraction of markdown code blocks.

## Shell Detection

The agent auto-detects whether it's running in a Unix-like shell (`ls`, `cat`, `grep`) or Windows cmd (`dir`, `type`, `findstr`) and generates appropriate commands.

## Docker

```bash
docker build -t rovo-dev .
docker run -it --rm --network host rovo-dev
```
