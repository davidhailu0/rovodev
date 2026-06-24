import json
import os
import sys

import inquirer
import ollama

from env import BashSandboxEnv, TARGET_TOKEN
from agent import RovoDevAgent

OLLAMA_DEFAULT_HOST = "http://localhost:11434"
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".rovodev_config")


def sanitise_host(host: str) -> str:
    host = host.strip()
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host.rstrip("/").replace("://0.0.0.0", "://127.0.0.1")


def resolve_ollama_host() -> str:
    env_host = os.environ.get("OLLAMA_HOST", "").strip().replace("0.0.0.0", "127.0.0.1")
    return sanitise_host(env_host) if env_host else OLLAMA_DEFAULT_HOST


def get_available_models(host: str) -> list[str]:
    try:
        client = ollama.Client(host=host)
        response = client.list()
        if hasattr(response, "models"):
            names = [m.model for m in response.models]
        else:
            names = [m["model"] for m in response["models"]]
        return sorted(names)
    except Exception:
        return []


def pick_model(host_hint: str | None = None) -> tuple[str | None, str | None]:
    host = host_hint or resolve_ollama_host()
    print(f"Connecting to Ollama at {host}...")
    models = get_available_models(host)
    if models:
        answer = inquirer.prompt([
            inquirer.List("model", message="Select a model", choices=[(m, m) for m in models], carousel=True)
        ])
        return (answer["model"], host) if answer else (None, host)

    print(f"Could not reach Ollama at {host}")
    answer = inquirer.prompt([
        inquirer.List("action", message="What now?", choices=[
            ("Retry", "retry"),
            ("Enter different host", "change_host"),
            ("Skip — manual only", "manual"),
        ])
    ])
    if answer is None:
        return None, host
    if answer["action"] == "retry":
        return pick_model(host)
    if answer["action"] == "change_host":
        h = inquirer.prompt([inquirer.Text("host", message="Ollama host URL", default=host)])
        return pick_model(sanitise_host(h["host"])) if h else (None, host)
    return None, host


def build_agent(model_name: str | None, host: str | None) -> RovoDevAgent | None:
    if model_name is None:
        return None
    try:
        return RovoDevAgent(model=model_name, host=host)
    except Exception as e:
        print(f"Failed to initialise agent: {e}")
        return None


def load_config() -> dict:
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_config(model: str | None, host: str | None) -> None:
    try:
        with open(CONFIG_PATH, "w") as f:
            json.dump({"model": model, "host": host}, f)
    except Exception:
        pass


def show_help():
    print()
    print("  Commands:")
    print("    <Enter>        run next autonomous step")
    print("    /model         change model")
    print("    /manual <cmd>  run a shell command in the sandbox")
    print("    /reset         reset environment")
    print("    /help          show this help")
    print("    /exit          quit")
    print()


def run_autonomous_step(agent, env, obs, step, total_reward):
    text_response, obs, step, total_reward, terminated = agent.act(obs, step, total_reward, env)
    print(f"\n{text_response}\n")
    if terminated:
        print(f"SUCCESS! Token found: {TARGET_TOKEN}  |  Final Reward: {total_reward:.1f}")
    return obs, step, total_reward, terminated


def run_cli():
    env = BashSandboxEnv()
    config = load_config()

    saved_model = config.get("model")
    saved_host = config.get("host")
    if saved_model and saved_host:
        print(f"Using saved model: {saved_model}")
        model_name, ollama_host = saved_model, saved_host
        agent = build_agent(model_name, ollama_host)
        if agent is None:
            model_name, ollama_host = pick_model()
            agent = build_agent(model_name, ollama_host)
    else:
        model_name, ollama_host = pick_model()
        agent = build_agent(model_name, ollama_host)
    save_config(model_name, ollama_host)

    obs = "Sandbox reset. Ready for commands."
    step = 0
    total_reward = 0.0
    model_label = (model_name or "manual-only").split(":")[0] if model_name else "manual-only"

    print()
    print("=" * 50)
    print(f"  RovoDev Sandbox  |  Model: {model_label}")
    print("  Type /help for commands, /exit to quit")
    print("=" * 50)

    if agent is None:
        print("\nNo agent configured. Use /model to pick one.")
    else:
        try:
            obs, step, total_reward, terminated = run_autonomous_step(agent, env, obs, step, total_reward)
        except Exception as e:
            print(f"[ERROR] {e}")
        if terminated:
            env.close()
            sys.exit(0)

    while True:
        try:
            inp = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not inp:
            if agent is None:
                print("No agent configured. Use /model to pick one.")
                continue
            try:
                obs, step, total_reward, terminated = run_autonomous_step(agent, env, obs, step, total_reward)
            except Exception as e:
                print(f"[ERROR] {e}")
                continue
            if terminated:
                break
            continue

        if inp.startswith("/"):
            parts = inp.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd == "/exit":
                print("Goodbye!")
                break

            elif cmd == "/help":
                show_help()

            elif cmd == "/model":
                model_name, ollama_host = pick_model(ollama_host)
                if model_name:
                    agent = build_agent(model_name, ollama_host)
                    save_config(model_name, ollama_host)
                    model_label = model_name.split(":")[0]
                    print(f"Switched to {model_label}")

            elif cmd == "/reset":
                obs, _ = env.reset()
                step = 0
                total_reward = 0.0
                print("Environment reset.")

            elif cmd == "/manual":
                if not arg:
                    print("Usage: /manual <shell command>")
                    continue
                try:
                    obs, reward, terminated, truncated, info = env.step(arg)
                except Exception as e:
                    print(f"[ERROR] {e}")
                    continue
                step += 1
                total_reward += reward
                print(f"\n--- Output ---\n{obs}")
                if terminated:
                    print(f"\nSUCCESS! Token found: {TARGET_TOKEN}  |  Final Reward: {total_reward:.1f}")
                    break

            else:
                print(f"Unknown command: {cmd}. Type /help for available commands.")

        else:
            if agent is None:
                print("No agent configured. Use /model to pick one, or /manual to run a shell command.")
                continue
            try:
                text_response, obs, step, total_reward, terminated = agent.act(
                    f"User query: {inp}\n\nCurrent environment state:\n{obs}",
                    step, total_reward, env
                )
            except Exception as e:
                print(f"[ERROR] {e}")
                continue
            print(f"\n{text_response}\n")
            if terminated:
                print(f"SUCCESS! Token found: {TARGET_TOKEN}  |  Final Reward: {total_reward:.1f}")
                break

    env.close()
    sys.exit(0)


if __name__ == "__main__":
    run_cli()
