import os
import shutil
import string
import subprocess
import tempfile

import gymnasium as gym
from gymnasium import spaces


SANDBOX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox")
TARGET_TOKEN = "SUCCESS_TOKEN_123"

MOCK_REPO = {
    "src/__init__.py": "",
    "src/main.py": (
        "def hello():\n"
        '    return "Hello from RovoDev sandbox!"\n'
        "\n\n"
        "if __name__ == \"__main__\":\n"
        "    print(hello())\n"
    ),
    "tests/__init__.py": "",
    "tests/test_main.py": (
        "from src import main\n"
        "\n\n"
        "def test_hello():\n"
        '    assert main.hello() == "Hello from RovoDev sandbox!"\n'
    ),
    "configs/config.yaml": (
        "app:\n"
        "  name: rovodev-sandbox\n"
        "  version: 0.1.0\n"
        "  debug: false\n"
    ),
    "logs/app.log": (
        "2024-06-24 10:00:00 INFO Application startup complete\n"
        "2024-06-24 10:00:01 INFO Running health checks\n"
        f"2024-06-24 10:00:02 INFO Deployment verification: {TARGET_TOKEN}\n"
        "2024-06-24 10:00:03 INFO All services healthy\n"
    ),
    "README.md": "# RovoDev Sandbox Project\n\nA mock repository for RL training.\n",
    ".gitignore": "__pycache__/\n.venv/\n",
}


def _build_sandbox(sandbox_path: str) -> None:
    if os.path.exists(sandbox_path):
        shutil.rmtree(sandbox_path)
    for rel_path, content in MOCK_REPO.items():
        full_path = os.path.join(sandbox_path, rel_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w") as f:
            f.write(content)


class BashSandboxEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, render_mode: str | None = None, sandbox_path: str | None = None):
        super().__init__()
        self.render_mode = render_mode
        self.sandbox_path = sandbox_path or SANDBOX_DIR

        self.action_space = spaces.Text(max_length=4096, charset=string.printable)
        self.observation_space = spaces.Text(max_length=65536, charset=string.printable)

        self._setup_sandbox()
        self.current_step = 0
        self.total_reward = 0.0
        self.last_observation = ""

    def _setup_sandbox(self) -> None:
        _build_sandbox(self.sandbox_path)

    def _check_token(self, text: str) -> bool:
        return TARGET_TOKEN in text

    def step(self, action: str):
        assert self.action_space.contains(action), f"Invalid action: {action!r}"

        try:
            result = subprocess.run(
                action,
                capture_output=True,
                text=True,
                shell=True,
                cwd=self.sandbox_path,
                timeout=30,
            )
            observation = result.stdout + result.stderr
        except subprocess.TimeoutExpired:
            observation = "[TIMEOUT] Command exceeded 30s limit"
        except Exception as e:
            observation = f"[ERROR] {e}"

        self.last_observation = observation
        self.current_step += 1

        reward = -1.0
        terminated = False

        if self._check_token(observation):
            reward += 100.0
            terminated = True

        self.total_reward += reward

        if self.render_mode == "human":
            print(f"$ {action}\n{observation}")
        elif self.render_mode == "ansi":
            print(f"$ {action}\n{observation}")

        return observation, reward, terminated, False, {"step": self.current_step}

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._setup_sandbox()
        self.current_step = 0
        self.total_reward = 0.0
        self.last_observation = ""
        return "Sandbox reset. Ready for commands.", {}

    def render(self):
        if self.render_mode == "ansi":
            return self.last_observation
        return None

    def close(self):
        pass
