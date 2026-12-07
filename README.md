# Agentic Chatbot

A streaming chatbot built with LangGraph, LangChain, Ollama, and Streamlit. The
LangGraph workflow keeps conversation state in memory and streams model output
to the browser as it is generated.

## Features

- Streaming responses in a Streamlit chat interface
- Conversation memory using LangGraph checkpoints
- Separate conversation threads for each new chat
- Support for local Ollama models and Google Gemini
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

3. Set `QWEN_MODEL` in `.env` to a model installed in Ollama. The sample
   configuration uses `qwen3.5:4b`.

4. Download the configured model if it is not already installed:

   ```bash
   ollama pull qwen3.5:4b
   ```

5. Make sure Ollama is running, then start the Streamlit application:

   ```bash
   uv run streamlit run app.py
   ```

Open the local URL printed by Streamlit, normally
`http://localhost:8501`.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `QWEN_MODEL` | Ollama model used by the chatbot's current default configuration |
| `OLLAMA_MODEL` | Alternative Ollama model used when `get_llm("ollama")` is selected |
| `OLLAMA_BASE_URL` | Ollama server URL; defaults to the local Ollama service |
| `OLLAMA_API_KEY` | Optional credential for an authenticated Ollama-compatible server |
| `GOOGLE_API_KEY` | Required when `get_llm("gemini")` is selected |
| `OPENAI_API_KEY` | Reserved for an OpenAI-backed model configuration |

Never commit `.env` or real API keys. `sample.env` contains placeholders that
are safe to copy.

## Run the streaming example

The command-line example streams a sample response using the compiled graph:

```bash
uv run python test.py
```

## Project structure

```text
.
├── agentic_chatbot_backend.py  # Model selection and LangGraph workflow
├── app.py                      # Streamlit chat interface
├── test.py                     # Command-line streaming example
├── research/                   # Research notebook and experiments
├── pyproject.toml              # Project metadata and dependencies
├── sample.env                  # Environment variable template
└── uv.lock                     # Reproducible dependency lockfile
```

## Notes

The included `MemorySaver` stores checkpoints in the running Python process.
Conversation history is therefore reset when the application restarts. Use a
persistent LangGraph checkpointer before deploying the application where chat
history must survive restarts.
