"""
Helpers to load/unload the local LLM model via the llama.cpp HTTP API.
When using the Anthropic provider these are no-ops.
"""

import argparse
import time
import requests


def load_model(base_url: str, model_path: str, timeout: int = 120) -> None:
    """Load a model into the llama.cpp server and wait until healthy."""
    resp = requests.post(
        f"{base_url}/models/load",
        json={"model": model_path},
        timeout=30,
    )
    resp.raise_for_status()
    _wait_healthy(base_url, timeout)
    _wait_for_model_status(base_url, model_path, target_state="loaded", timeout=timeout)


def unload_model(base_url: str, model_path: str, timeout: int = 120) -> None:
    """Unload a model from the llama.cpp server to free VRAM."""
    resp = requests.post(
        f"{base_url}/models/unload",
        json={"model": model_path},
        timeout=30,
    )
    resp.raise_for_status()
    _wait_for_model_status(
        base_url, model_path, target_state="unloaded", timeout=timeout
    )


def _wait_healthy(base_url: str, timeout: int) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{base_url}/health", timeout=5)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise TimeoutError(
        f"llama.cpp server at {base_url} did not become healthy within {timeout}s"
    )


def _wait_for_model_status(
    base_url: str, model_path: str, target_state: str, timeout: int
) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{base_url}/models", timeout=5)
            # Get the 'data' field which is a list of models, find the one with
            # matching 'model_path', and check its 'status'.
            if r.status_code == 200:
                models = r.json().get("data", [])
                for model in models:
                    if model.get("id") == model_path:
                        if model.get("status").get("value") == target_state:
                            return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise TimeoutError(
        f"llama.cpp server at {base_url} did not reach target state '{target_state}' for model '{model_path}' within {timeout}s"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://localhost:8080")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument(
        "--action",
        choices=["load", "unload", "health_check", "query"],
        default="health_check",
    )
    args = parser.parse_args()

    if args.action == "load":
        print(f"Loading model {args.model} into llama.cpp server at {args.server}...")
        load_model(args.server, args.model)
        print("Model loaded and server is healthy.")
    elif args.action == "unload":
        print(f"Unloading model {args.model} from llama.cpp server at {args.server}...")
        unload_model(args.server, args.model)
        print("Model unloaded.")
    elif args.action == "health_check":
        print(f"Checking health of llama.cpp server at {args.server}...")
        _wait_healthy(args.server, timeout=30)
        print("Server is healthy.")
    elif args.action == "query":
        print(f"Querying llama.cpp server at {args.server} for loaded models...")
        r = requests.get(f"{args.server}/models", timeout=10)
        r.raise_for_status()
        models = r.json().get("models", [])
        print(f"Loaded models: {models}")


if __name__ == "__main__":
    main()
