"""Checks that a team member's machine is ready to run the project."""

import importlib
import os
import sys

REQUIRED_PACKAGES = {
    "google.adk": "google-adk",
    "litellm": "litellm",
    "openai": "openai",
    "pydantic": "pydantic",
    "dotenv": "python-dotenv",
    "requests": "requests",
    "sentence_transformers": "sentence-transformers",
    "qdrant_client": "qdrant-client",
    "rank_bm25": "rank-bm25",
    "pypdf": "pypdf",
    "streamlit": "streamlit",
}
MIN_PYTHON = (3, 11)
# Same prefix as in taxhelper/models.py; this script only uses the standard library and requests
# so that it still runs when packages are missing.
SERVER_PREFIX = "server/"


def report(ok, message):
    print(f"[{'OK' if ok else 'FAIL'}] {message}")
    return ok


def check_python():
    version = sys.version_info[:2]
    return report(version >= MIN_PYTHON, f"Python {version[0]}.{version[1]} (needed: 3.11 or newer)")


def check_packages():
    missing = []
    for module, package in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    if missing:
        return report(False, "missing packages: " + ", ".join(missing) + " (run: pip install -r requirements.txt)")
    return report(True, "all packages installed")


def check_env_file():
    if not os.path.exists(".env"):
        return report(False, ".env not found (copy .env.example to .env)")
    return report(True, ".env found")


def check_ollama(base_url, wanted_models):
    import requests

    try:
        tags = requests.get(f"{base_url}/api/tags", timeout=5).json()
    except requests.RequestException:
        return report(False, f"Ollama not reachable at {base_url} (is Ollama running?)")
    report(True, f"Ollama running at {base_url}")

    # "gemma3" in .env means "gemma3:latest" in Ollama
    pulled = {m["name"] for m in tags.get("models", [])}
    pulled |= {name.removesuffix(":latest") for name in pulled}
    all_pulled = True
    for model in wanted_models:
        all_pulled &= report(model in pulled, f"model {model} pulled" if model in pulled
                             else f"model {model} missing (run: ollama pull {model})")
    return all_pulled


def check_server(base_url, api_key, wanted_models):
    """Only lists the models: a test request could load a cold model and block a shared GPU."""
    import requests

    if not base_url or not api_key:
        return report(False, "SERVER_BASE_URL and SERVER_API_KEY must be set for " + ", ".join(wanted_models))
    try:
        response = requests.get(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
    except requests.RequestException:
        return report(False, f"server not reachable at {base_url}")
    if response.status_code != 200:
        return report(False, f"server at {base_url} answered {response.status_code} (check SERVER_API_KEY)")
    report(True, f"server reachable at {base_url}")
    offered = {model["id"] for model in response.json().get("data", [])}
    all_offered = True
    for model in wanted_models:
        name = model.removeprefix(SERVER_PREFIX)
        all_offered &= report(name in offered, f"model {model} offered by the server" if name in offered
                              else f"model {model} not offered (available: {', '.join(sorted(offered))})")
    return all_offered


def main():
    checks_passed = [check_python(), check_packages(), check_env_file()]
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model = os.getenv("LLM_MODEL")
    if not llm_model:
        report(False, "LLM_MODEL is not set in .env (copy .env.example to .env)")
        print("\nSome checks failed, see above.")
        return
    models = {llm_model, os.getenv("JUDGE_MODEL") or llm_model}
    server_models = sorted(model for model in models if model.startswith(SERVER_PREFIX))
    checks_passed.append(check_ollama(base_url, sorted(models - set(server_models))))
    if server_models:
        checks_passed.append(check_server(os.getenv("SERVER_BASE_URL"), os.getenv("SERVER_API_KEY"), server_models))
    print("\nReady." if all(checks_passed) else "\nSome checks failed, see above.")


if __name__ == "__main__":
    main()
