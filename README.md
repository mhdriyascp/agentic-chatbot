# Agentic Chatbot

A streaming chatbot built with LangGraph, LangChain, Ollama, and Streamlit. The
LangGraph workflow streams model output to the browser and supports either
in-memory conversation state or persistent SQLite-backed chat history.

## Features

- Streaming responses in a Streamlit chat interface
- Conversation memory using LangGraph checkpoints
- Separate conversation threads for each new chat
- Persistent chat history with SQLite
- Saved-chat selection and transcript restoration from the sidebar
- Support for local Ollama models and Google Gemini
- Agentic tool calling for web search, calculations, stock prices, and weather
- Live tool-progress indicators without exposing tool inputs or outputs
- Environment-based model configuration

## Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) for the default local model setup

## Setup

1. Install the project dependencies:

   ```bash
   uv sync
   ```

2. Create your local environment file:

   ```bash
   cp sample.env .env
   ```

3. Set `QWEN_MODEL` in `.env` to a model installed in Ollama. Both Streamlit
   applications currently use this variable, and the sample configuration uses
   `qwen3.5:4b`.

4. Download the configured model if it is not already installed:

   ```bash
   ollama pull qwen3.5:4b
   ```

5. Make sure Ollama is running, then start the persistent Streamlit
   application:

   ```bash
   uv run streamlit run app_db.py
   ```

Open the local URL printed by Streamlit, normally
`http://localhost:8501`.

The persistent application creates `db/chatbot.db` automatically. Database
files are local runtime data and are excluded from Git.

To run the original in-memory version instead:

```bash
uv run streamlit run app.py
```

Its conversation history is available only while the Python process remains
running.

## Run the tool-enabled chatbot

The tool-enabled application persists conversations in SQLite and lets the
model choose from Tavily web search, a calculator, Alpha Vantage stock quotes,
and OpenWeather current conditions:

```bash
uv run streamlit run app_tools.py
```

Add the API keys for the tools you intend to use to `.env`. The calculator
does not require a key. While a tool runs, the interface shows a readable
progress status and then streams the model's final answer.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `QWEN_MODEL` | Ollama model currently used by both Streamlit applications |
| `OLLAMA_MODEL` | Alternative Ollama model used when `get_llm("ollama")` is selected |
| `OLLAMA_BASE_URL` | Ollama server URL; defaults to the local Ollama service |
| `OLLAMA_API_KEY` | Optional credential for an authenticated Ollama-compatible server |
| `GOOGLE_API_KEY` | Required when `get_llm("gemini")` is selected |
| `OPENAI_API_KEY` | Reserved for an OpenAI-backed model configuration |
| `TAVILY_API_KEY` | Required for Tavily web search in the tool-enabled chatbot |
| `ALPHA_VANTAGE_API_KEY` | Required for stock-price lookups |
| `OPENWEATHER_API_KEY` | Required for current-weather lookups |

Never commit `.env` or real API keys. `sample.env` contains placeholders that
are safe to copy.

## Run the streaming example

The command-line example streams a sample response using the compiled graph:

```bash
uv run python tests/cli_chat.py
```

## Project structure

```text
.
├── agentic_chatbot_backend.py    # In-memory LangGraph workflow
├── agentic_chatbot_db_backend.py # SQLite-backed LangGraph workflow
├── agentic_chatbot_tool_backend.py # SQLite workflow with agent tools
├── app.py                        # In-memory Streamlit chat interface
├── app_db.py                     # Persistent Streamlit chat interface
├── app_tools.py                  # Tool-enabled Streamlit chat interface
├── db/                           # Local SQLite data (created at runtime)
├── research/                     # Workflow and tool-calling notebooks
├── tests/
│   └── cli_chat.py               # Command-line streaming example
├── pyproject.toml                # Project metadata and dependencies
├── sample.env                    # Environment variable template
└── uv.lock                       # Reproducible dependency lockfile
```

## Notes

`app.py` uses `MemorySaver`, so its checkpoints reset when the application
process stops. `app_db.py` uses `SqliteSaver`, stores checkpoints in
`db/chatbot.db`, and can restore saved threads after an application restart.

The SQLite backend resolves the database path relative to the project module,
so it does not depend on the directory from which Streamlit is launched.

The streaming configuration in `app_db.py` also includes an optional commented
`run_name` entry. Uncomment it when a stable run label is needed for LangChain
or LangGraph tracing.
