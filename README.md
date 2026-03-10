# LangGraph Chatbot Demo

## Project structure

- `main.py`: graph definition (`chatbot` + `tools` nodes) + run loop
- `chatbox.py`: LLM initialization from environment variables
- `requirements.txt`: Python dependencies

## Where to put your code

Now the graph uses `TavilySearch` as a tool node:

```python
def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

graph_builder.add_node("chatbot", chatbot)
graph_builder.add_node("tools", ToolNode(tools=tools))
```

and routing:

```python
graph_builder.add_edge(START, "chatbot")
graph_builder.add_conditional_edges("chatbot", tools_condition)
graph_builder.add_edge("tools", "chatbot")
```

This should be placed in `main.py` before `graph_builder.compile()`.

## Setup

Configure `.env` in the project root (already loaded automatically by `chatbox.py`):

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://your-proxy-or-openai-endpoint/v1
OPENAI_MODEL=openai:gpt-4.1
TAVILY_API_KEY=your_tavily_api_key
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=langgraph_test
```

You can copy from `.env.example`.

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run:

```powershell
python main.py
```

Type `exit` to quit.

## LangSmith tracing (recommended)

When `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set, each graph run,
LLM call, and tool call will be traceable in LangSmith.

The app startup will print tracing status so you can verify it's enabled.

## Troubleshooting

If your provider/key rejects tool-calling payloads (common with some proxy endpoints),
the app will automatically switch to `LLM-only mode` at startup.

In that mode:
- chat still works
- Tavily tool execution is disabled

To re-enable tool-calling mode, use an endpoint/key pair that supports OpenAI tool calls.
