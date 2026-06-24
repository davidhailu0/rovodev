import re
import subprocess
import sys

import ollama


def _detect_shell() -> str:
    if sys.platform != "win32":
        return "unix"
    try:
        result = subprocess.run("where ls", capture_output=True, shell=True, timeout=3)
        if result.returncode == 0:
            return "unix"
    except Exception:
        pass
    return "win"


SHELL = _detect_shell()

RUN_SHELL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Execute a shell command in the sandbox and return its output",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute",
                }
            },
            "required": ["command"],
        },
    },
}

SYSTEM_PROMPT = (
    "You are RovoDev, an autonomous developer agent operating inside a sandboxed terminal environment. "
    "Your goal is to explore the codebase, find the deployment verification token hidden somewhere in the project, "
    "and extract it. You have full shell access inside the sandbox.\n\n"
    f"The shell is {SHELL}. Use the correct commands for this shell.\n"
    f"  Shell commands: {'ls, cat, grep, echo, cd, find, pwd' if SHELL == 'unix' else 'dir, type, findstr, echo, cd'}\n\n"
    "Rules:\n"
    "1. Use the fewest commands possible — each step costs -1.0 reward.\n"
    "2. Finding and revealing the token grants +100.0 reward and ends the episode.\n"
    "3. Use the `run_shell` tool to execute commands if available. "
    "Otherwise output your command in a markdown code block labeled ```sh or ```bash.\n"
    "4. Think step by step inside <think>...</think> tags."
)

TOOLS = [RUN_SHELL_TOOL]

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
CODE_BLOCK_RE = re.compile(r"```(?:bash|sh|shell|python)?\s*\n(.*?)```", re.DOTALL)
INLINE_RE = re.compile(r"`([^`]+)`")


def extract_command(response_text: str) -> str | None:
    cleaned = THINK_RE.sub("", response_text)
    match = CODE_BLOCK_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    match = INLINE_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    lines = [l.strip() for l in cleaned.strip().splitlines() if l.strip()]
    for line in lines:
        if not line.startswith(("#", "//", "```")):
            return line
    return None


class RovoDevAgent:
    def __init__(self, model: str = "deepseek-r1:8b", host: str | None = None, timeout: int = 120):
        self.model = model
        self.client = ollama.Client(host=host, timeout=timeout) if host else ollama.Client(timeout=timeout)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._supports_tools: bool | None = None

    def _chat(self, use_tools: bool):
        kwargs = dict(model=self.model, messages=self.messages)
        if use_tools:
            kwargs["tools"] = TOOLS
        return self.client.chat(**kwargs)

    def _handle_tool_calls(self, tool_calls, obs, step, total_reward, env):
        for tc in tool_calls:
            func = tc["function"]
            if func["name"] == "run_shell":
                command = func["arguments"]["command"]
                print(f"$ {command}")
                obs, reward, terminated, truncated, info = env.step(command)
                step += 1
                total_reward += reward
                result = obs
                self.messages.append({
                    "role": "tool",
                    "content": f"[exit code {0 if not terminated else 0}]\n{result}",
                    "name": "run_shell",
                })
                if terminated:
                    msg = f"Found the deployment verification token! Total reward: {total_reward:.1f}"
                    self.messages.append({"role": "assistant", "content": msg})
                    return msg, obs, step, total_reward, True
        return None

    def act(self, observation: str, step: int, total_reward: float, env) -> tuple[str, str, int, float, bool]:
        user_msg = (
            f"--- Step {step} | Total Reward: {total_reward:.1f} ---\n"
            f"Shell: {SHELL}\n\n"
            f"Current environment state:\n{observation}\n\n"
            "What command should I run next?"
        )
        self.messages.append({"role": "user", "content": user_msg})

        print(f"\n[{self.model}] Reasoning...\n")

        use_tools = self._supports_tools is not False

        if use_tools:
            try:
                response = self._chat(use_tools=True)
            except ollama.ResponseError as e:
                if "does not support tools" in str(e):
                    self._supports_tools = False
                    use_tools = False
                    response = self._chat(use_tools=False)
                else:
                    self.messages.pop()
                    raise
            except Exception:
                self.messages.pop()
                raise
        else:
            response = self._chat(use_tools=False)

        message = response["message"]
        tool_calls = message.get("tool_calls")

        if tool_calls:
            self._supports_tools = True
            self.messages.append({"role": "assistant", "content": message.get("content", ""), "tool_calls": tool_calls})
            result = self._handle_tool_calls(tool_calls, observation, step, total_reward, env)
            if result:
                return result

            follow_up = self._chat(use_tools=True)
            msg2 = follow_up["message"]
            tc2 = msg2.get("tool_calls")
            if tc2:
                self.messages.append({"role": "assistant", "content": msg2.get("content", ""), "tool_calls": tc2})
                result = self._handle_tool_calls(tc2, observation, step, total_reward, env)
                if result:
                    return result
                follow_up = self._chat(use_tools=True)
                msg2 = follow_up["message"]

            agent_content: str = msg2.get("content", "") or ""
            self.messages.append({"role": "assistant", "content": agent_content})
            return agent_content, env.last_observation, step, total_reward, False

        agent_content: str = message.get("content", "") or ""
        self.messages.append({"role": "assistant", "content": agent_content})

        command = extract_command(agent_content)
        if command:
            print(f"$ {command}")
            obs, reward, terminated, truncated, info = env.step(command)
            step += 1
            total_reward += reward
            print(f"\n--- Output ---\n{obs}")
            return agent_content, obs, step, total_reward, terminated

        return agent_content, observation, step, total_reward, False
