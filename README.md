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
- PDF attachments and retrieval-augmented generation (RAG) with FAISS
- ChatGPT-style document attachments in the message composer
- Automatic saved-chat titles based on the first user message
- Human-in-the-loop approval for sensitive tool actions
- Inline Approve/Decline controls backed by durable LangGraph interrupts
- Editable HITL and RAG learning diagrams in Excalidraw format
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

3. Set `QWEN_MODEL` in `.env` to a model installed in Ollama. The persistent,
   tool-enabled, RAG, and HITL applications use this variable, and the sample
   configuration uses `qwen3.5:4b`.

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

## Run the RAG chatbot

The RAG application combines the agent tools with PDF question answering. It
accepts a PDF from the attachment button in the chat composer, extracts and
splits its text, creates Gemini embeddings, and stores the resulting vectors in
a local FAISS index:

```bash
uv run streamlit run app_rag.py
```

Set `GOOGLE_API_KEY` in `.env` before uploading a document. Ollama must also be
running with the model configured by `QWEN_MODEL`. After attaching a PDF, send
a question in the same message. Sending an attachment without text requests a
summary automatically.

The interface reports document indexing and tool activity without displaying
raw tool inputs or retrieved chunks. The backend checks the FAISS index before
each model turn and requires the RAG tool for document-related questions, so
the model does not need to infer whether a PDF is available from the visible
chat message.

Only one document index is active at a time. Uploading another PDF replaces the
existing local index. Generated files under `faiss_db/` are runtime data and
are excluded from Git. PDFs must contain extractable text; scanned image-only
documents require OCR before upload.

## Run the HITL chatbot

The HITL application extends the RAG and tool-enabled workflow with a human
approval boundary for the simulated `purchase_stock` tool:

```bash
uv run streamlit run app_hitl.py
```

For example, enter:

```text
Buy 10 shares of Apple.
```

Qwen converts Apple to the `AAPL` symbol and calls `purchase_stock` with a
quantity of `10`. Before the tool returns a result, LangGraph calls
`interrupt()` and persists the exact workflow state. The interface then:

1. Displays the requested tool, stock symbol, and quantity.
2. Disables new chat messages while the workflow is paused.
3. Provides explicit **Approve** and **Decline** controls.
4. Resumes the same thread with `Command(resume=...)` after the decision.
5. Streams the final assistant response and retains pending approvals across
   Streamlit reruns or saved-chat navigation.

The stock purchase is a learning simulation and does not place a real trade.
Only `app_hitl.py` renders the approval interface; the RAG and tool-only apps do
not expose HITL controls.

## Learning diagrams

Open `HITL.excalidraw` and `RAG.excalidraw` with Excalidraw or a compatible
editor. They provide editable visual references for lifecycle, architecture,
code patterns, examples, failure modes, security controls, evaluation, and
production checklists. The accompanying research notebooks demonstrate the
same concepts in executable LangGraph examples.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `QWEN_MODEL` | Ollama model used by the persistent tool, RAG, and HITL applications |
| `OLLAMA_MODEL` | Alternative Ollama model used when `get_llm("ollama")` is selected |
| `OLLAMA_BASE_URL` | Ollama server URL; defaults to the local Ollama service |
| `OLLAMA_API_KEY` | Optional credential for an authenticated Ollama-compatible server |
| `GOOGLE_API_KEY` | Required for Gemini models and RAG document embeddings |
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
├── agentic_chatbot_rag_backend.py # Tool workflow with PDF retrieval
├── agentic_chatbot_hitl_backend.py # RAG/tool workflow with human approval
├── app.py                        # In-memory Streamlit chat interface
├── app_db.py                     # Persistent Streamlit chat interface
├── app_tools.py                  # Tool-enabled Streamlit chat interface
├── app_rag.py                    # PDF attachment and RAG chat interface
├── app_hitl.py                   # HITL approval and resume interface
├── HITL.excalidraw               # Editable HITL learning guide
├── RAG.excalidraw                # Editable RAG learning guide
├── db/                           # Local SQLite data (created at runtime)
├── faiss_db/                     # Generated local vector index (ignored)
├── pdf/                          # Sample PDF used by the RAG notebook
├── research/                     # Workflow, tool, RAG, and HITL notebooks
├── scripts/                      # Reproducible learning-diagram generator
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

The RAG backend similarly resolves `faiss_db/` relative to its module. The
saved FAISS index is loaded only from this trusted local application directory
because LangChain's FAISS document store uses pickle deserialization.

The streaming configuration in `app_db.py` also includes an optional commented
`run_name` entry. Uncomment it when a stable run label is needed for LangChain
or LangGraph tracing.
