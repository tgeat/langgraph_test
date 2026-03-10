import os
import subprocess
import sys
from pathlib import Path
from typing import Annotated

from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from typing_extensions import TypedDict

from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from chatbox import llm


class State(TypedDict):
    messages: Annotated[list, add_messages]


tool = TavilySearch(max_results=2)
tools = [tool]
llm_with_tools = llm.bind_tools(tools)

# Auto-switch to LLM-only mode if provider rejects tool-calling payloads.
ENABLE_TOOL_CALLS = True

graph_builder = StateGraph(State)


def is_auth_related_error(exc: Exception) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "authenticationerror" in text
        or "error code: 401" in text
        or "invalid_api_key" in text
        or "account_deactivated" in text
    )


def explain_llm_error(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()

    if "account_deactivated" in lowered:
        return (
            "OpenAI authentication failed: the account for OPENAI_API_KEY is deactivated.\n"
            "Please replace OPENAI_API_KEY in .env with an active key, then restart main.py."
        )
    if "invalid_api_key" in lowered or "incorrect api key" in lowered:
        return (
            "OpenAI authentication failed: invalid API key.\n"
            "Please update OPENAI_API_KEY in .env and restart main.py."
        )
    if "authenticationerror" in lowered or "error code: 401" in lowered:
        return (
            "OpenAI authentication failed (401).\n"
            "Check OPENAI_API_KEY/OPENAI_BASE_URL in .env and restart main.py."
        )
    return ""


def chatbot(state: State):
    global ENABLE_TOOL_CALLS

    if ENABLE_TOOL_CALLS:
        try:
            return {"messages": [llm_with_tools.invoke(state["messages"])]}
        except Exception as exc:
            # Some proxy/base_url setups accept plain chat calls but reject tool-calling payloads.
            if is_auth_related_error(exc):
                print(
                    "Tool-calling request was rejected by current provider/key. "
                    "Switching to LLM-only mode for this session."
                )
                ENABLE_TOOL_CALLS = False
                return {"messages": [llm.invoke(state["messages"])]}
            raise

    return {"messages": [llm.invoke(state["messages"])]}


# Register nodes
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools=tools))

# Define flow
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")

graph = graph_builder.compile()


def preflight_check_llm() -> bool:
    """
    1) Verify plain LLM call works.
    2) Try a tool-enabled request; if provider rejects it, fall back to LLM-only mode.
    """
    global ENABLE_TOOL_CALLS

    try:
        _ = llm.invoke("Reply with OK.")
    except Exception as exc:
        msg = explain_llm_error(exc)
        if msg:
            print(msg)
        else:
            print(f"LLM preflight failed: {type(exc).__name__}: {exc}")
        return False

    try:
        _ = llm_with_tools.invoke([HumanMessage(content="Reply with OK. Do not call tools.")])
        print("Tool-calling mode enabled.")
    except Exception as exc:
        if is_auth_related_error(exc):
            print(
                "Tool-calling mode is unavailable with current OPENAI_BASE_URL/OPENAI_API_KEY.\n"
                "The app will continue in LLM-only mode (no tool execution)."
            )
            ENABLE_TOOL_CALLS = False
        else:
            print(
                "Tool preflight failed for a non-auth reason. "
                "The app will continue in LLM-only mode."
            )
            ENABLE_TOOL_CALLS = False

    return True


def print_langsmith_status():
    tracing_flag = (
        os.getenv("LANGSMITH_TRACING", "").lower() == "true"
        or os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
    )
    has_api_key = bool(os.getenv("LANGSMITH_API_KEY"))
    project = os.getenv("LANGSMITH_PROJECT", "default")

    if tracing_flag and has_api_key:
        print(f"LangSmith tracing enabled (project={project}).")
    elif tracing_flag and not has_api_key:
        print("LangSmith tracing is ON but LANGSMITH_API_KEY is missing.")
    else:
        print("LangSmith tracing disabled.")


def save_and_open_graph_image(output_file: str = "graph.png"):
    try:
        png_bytes = graph.get_graph().draw_mermaid_png()
        image_path = Path(output_file).resolve()
        image_path.write_bytes(png_bytes)
        print(f"Graph image saved: {image_path}")

        if sys.platform.startswith("win"):
            os.startfile(str(image_path))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(image_path)])
        else:
            subprocess.Popen(["xdg-open", str(image_path)])
    except Exception as exc:
        print(f"Graph image generation/open skipped: {exc}")


def run_chat():
    mode = "tool-enabled" if ENABLE_TOOL_CALLS else "LLM-only"
    print(f"LangGraph chatbot started ({mode}). Type 'exit' to quit.")
    history = []

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        try:
            result = graph.invoke({"messages": history + [HumanMessage(content=user_input)]})
        except Exception as exc:
            msg = explain_llm_error(exc)
            if msg:
                print(msg)
                break
            print(f"Runtime error: {type(exc).__name__}: {exc}")
            break

        assistant_msg = result["messages"][-1]
        print(f"Bot: {assistant_msg.content}")

        history = result["messages"]


if __name__ == "__main__":
    print_langsmith_status()
    if not preflight_check_llm():
        sys.exit(1)
    save_and_open_graph_image()
    run_chat()
