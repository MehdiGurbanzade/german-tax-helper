"""Checks that a team member's machine is ready to run the project."""

import importlib
import os
import sys

REQUIRED_PACKAGES = {
    "pydantic": "pydantic",
    "dotenv": "python-dotenv",
    "requests": "requests",
    "sentence_transformers": "sentence-transformers",
    "qdrant_client": "qdrant-client",
    "rank_bm25": "rank-bm25",
    "streamlit": "streamlit",
}
MIN_PYTHON = (3, 11)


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
    # Imported here, not at the top: if requests is missing, the script should still run
    # and say so in check_packages instead of crashing at the first line.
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


def check_server(base_url, model, api_key):
    """Optional: without the server the app still works with the local model only."""
    import requests

    if not (base_url and model and api_key):
        return report(True, "no course server set, the local model answers (optional)")
    try:
        response = requests.get(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
        response.raise_for_status()
    except requests.RequestException as error:
        return report(False, f"server {base_url} not usable ({error.__class__.__name__}); check SERVER_API_KEY")
    served = {entry["id"] for entry in response.json().get("data", [])}
    return report(model in served, f"server model {model} available" if model in served
                  else f"server has no model {model}, only: {', '.join(sorted(served))}")


def main():
    checks_passed = [check_python(), check_packages(), check_env_file()]
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        # check_packages has already reported it; the other checks still run.
        pass
    llm_model = os.getenv("LLM_MODEL")
    if not llm_model:
        report(False, "LLM_MODEL is not set in .env (copy .env.example to .env)")
        print("\nSome checks failed, see above.")
        return
    checks_passed.append(check_ollama(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"), [llm_model]))
    checks_passed.append(check_server(os.getenv("SERVER_BASE_URL"), os.getenv("SERVER_MODEL"),
                                      os.getenv("SERVER_API_KEY")))
    print("\nReady." if all(checks_passed) else "\nSome checks failed, see above.")


if __name__ == "__main__":
    main()
