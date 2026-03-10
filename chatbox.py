import os
from pathlib import Path

from langchain.chat_models import init_chat_model


def load_project_env(env_filename: str = ".env"):
    """
    Load key=value pairs from a project-local .env file.
    Existing process env vars take precedence.
    """
    env_path = Path(__file__).resolve().parent / env_filename
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue

        key, value = stripped.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def build_llm():
    """
    Build the chat model from environment variables.

    Required:
    - OPENAI_API_KEY

    Optional:
    - OPENAI_BASE_URL
    - OPENAI_MODEL (default: openai:gpt-4.1)
    """
    model_name = os.getenv("OPENAI_MODEL", "openai:gpt-4.1")
    return init_chat_model(model_name)


load_project_env()

# Keep both env names in sync for tracing compatibility.
if os.getenv("LANGSMITH_TRACING") and not os.getenv("LANGCHAIN_TRACING_V2"):
    os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGSMITH_TRACING", "")
if os.getenv("LANGCHAIN_TRACING_V2") and not os.getenv("LANGSMITH_TRACING"):
    os.environ["LANGSMITH_TRACING"] = os.getenv("LANGCHAIN_TRACING_V2", "")

llm = build_llm()
