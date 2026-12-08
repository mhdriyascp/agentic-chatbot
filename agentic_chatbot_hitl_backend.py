import math
import os
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_tavily import TavilySearch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

load_dotenv()

MODULE_DIR = Path(__file__).resolve().parent
RAG_INDEX_PATH = MODULE_DIR / "faiss_db"


def get_llm(model_name: str = "ollama", temperature: float = 0.0):
    """Return the appropriate LLM based on the model_name parameter."""
    if model_name == "ollama":
        ollama_model = os.getenv("OLLAMA_MODEL")
        return ChatOllama(
            model=ollama_model,
            temperature=temperature,
            reasoning=False,
            keep_alive="10m",
            num_ctx=4096,
            num_predict=700,
        )
    elif model_name == "qwen":
        qwen_model = os.getenv("QWEN_MODEL")
        return ChatOllama(
            model=qwen_model,
            temperature=temperature,
            reasoning=False,
            keep_alive="10m",
            num_ctx=4096,
            num_predict=700,
        )
    elif model_name == "gemini":
        gemini_model = "gemini-3.6-flash"
        return ChatGoogleGenerativeAI(
            model=gemini_model,
            temperature=temperature
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}. Supported values are 'ollama', 'qwen', and 'gemini'.")

llm_model = get_llm(model_name="qwen", temperature=0.0)

# Embeddings model
embeddings_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

def ingest_rag_document(file_path):
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    vector_store = FAISS.from_documents(chunks, embeddings_model)
    vector_store.save_local(RAG_INDEX_PATH)


def has_rag_document() -> bool:
    """Return whether a complete local FAISS document index is available."""
    return all(
        (RAG_INDEX_PATH / filename).is_file()
        for filename in ("index.faiss", "index.pkl")
    )


def get_retriever():
    vector_store = FAISS.load_local(
        folder_path=RAG_INDEX_PATH,
        embeddings=embeddings_model,
        allow_dangerous_deserialization=True,
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    return retriever


# rag tool

@tool
def rag_tool(query: str) -> str:
    """
    Retrieve relevant information from the PDF document.

    Use this tool when the user asks factual or conceptual questions
    that may be answered using the stored PDF documents.

    Args:
        query: The question or search query used to retrieve PDF content.
    """
    retriever = get_retriever()
    documents = retriever.invoke(query)

    if not documents:
        return "No relevant information was found in the PDF."

    formatted_documents = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page", "Unknown page")

        formatted_documents.append(
            f"Document {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(formatted_documents)

# Tools define
search_tool = TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced"
)


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Example: 2 + 2, math.sqrt(16), 10 * 5
    """

    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"

# Stock Price Tool
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        return {
            "error": (
                "Alpha Vantage API key is missing. Set the "
                "ALPHA_VANTAGE_API_KEY environment variable."
            )
        }

    response = requests.get(
        "https://www.alphavantage.co/query",
        params={
            "function": "GLOBAL_QUOTE",
            "symbol": symbol,
            "apikey": api_key,
        },
        timeout=10,
    )
    response.raise_for_status()
    return response.json()



@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes" / anything else).
    """
    # This pauses the graph and returns structured review context to the UI.
    decision = interrupt(
        {
            "kind": "tool_approval",
            "tool_name": "purchase_stock",
            "title": "Approve stock purchase",
            "message": f"Buy {quantity} shares of {symbol}?",
            "arguments": {
                "symbol": symbol,
                "quantity": quantity,
            },
            "notice": "This project simulates the order; no real trade is placed.",
        }
    )

    approved = (
        isinstance(decision, str) and decision.lower() == "yes"
    ) or (
        isinstance(decision, dict) and decision.get("decision") == "approve"
    )

    if approved:
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }

    return {
        "status": "cancelled",
        "message": f"Purchase of {quantity} shares of {symbol} was declined by human.",
        "symbol": symbol,
        "quantity": quantity,
    }


@tool
def get_current_weather(location: str) -> str:
    """
    Get the current real-time weather for a given city or location.

    Args:
        location: City or location name, for example:
                  "Dhaka", "London, UK", or "New York, US".

    Returns:
        A formatted current weather report.
    """

    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return (
            "Weather API key is missing. "
            "Set the OPENWEATHER_API_KEY environment variable."
        )

    try:
        # Step 1: Convert the location name into latitude and longitude
        geocoding_url = "https://api.openweathermap.org/geo/1.0/direct"

        geocoding_params = {
            "q": location,
            "limit": 1,
            "appid": api_key,
        }

        geo_response = requests.get(
            geocoding_url,
            params=geocoding_params,
            timeout=10,
        )
        geo_response.raise_for_status()

        locations: list[dict[str, Any]] = geo_response.json()

        if not locations:
            return f"Could not find the location: {location}"

        latitude = locations[0]["lat"]
        longitude = locations[0]["lon"]
        resolved_name = locations[0].get("name", location)
        country = locations[0].get("country", "")
        state = locations[0].get("state", "")

        # Step 2: Get current weather using latitude and longitude
        weather_url = "https://api.openweathermap.org/data/2.5/weather"

        weather_params = {
            "lat": latitude,
            "lon": longitude,
            "appid": api_key,
            "units": "metric",
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10,
        )
        weather_response.raise_for_status()

        weather_data = weather_response.json()

        temperature = weather_data["main"]["temp"]
        feels_like = weather_data["main"]["feels_like"]
        humidity = weather_data["main"]["humidity"]
        pressure = weather_data["main"]["pressure"]
        description = weather_data["weather"][0]["description"]
        wind_speed = weather_data.get("wind", {}).get("speed", "N/A")
        visibility_meters = weather_data.get("visibility")

        visibility_km = (
            round(visibility_meters / 1000, 1)
            if visibility_meters is not None
            else "N/A"
        )

        location_parts = [resolved_name]

        if state:
            location_parts.append(state)

        if country:
            location_parts.append(country)

        display_location = ", ".join(location_parts)

        return (
            f"Current weather in {display_location}:\n"
            f"- Condition: {description.title()}\n"
            f"- Temperature: {temperature}°C\n"
            f"- Feels like: {feels_like}°C\n"
            f"- Humidity: {humidity}%\n"
            f"- Pressure: {pressure} hPa\n"
            f"- Wind speed: {wind_speed} m/s\n"
            f"- Visibility: {visibility_km} km"
        )

    except requests.Timeout:
        return "The weather service request timed out. Please try again."

    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response else "unknown"

        if status_code == 401:
            return "The OpenWeather API key is invalid or inactive."

        return f"Weather API returned an HTTP error: {status_code}"

    except requests.RequestException as error:
        return f"Could not connect to the weather service: {error}"

    except (KeyError, TypeError, ValueError) as error:
        return f"Unexpected weather API response: {error}"

# Make tool list
tools = [
    rag_tool,
    search_tool,
    calculator,
    get_stock_price,
    purchase_stock,
    get_current_weather,
]

# Make the LLM tool-aware
llm_with_tools = llm_model.bind_tools(tools)

class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]


# graph nodes
# Nodes 1
def chat_node(state: ChatState):
    """LLM node that can answer directly or call an appropriate tool."""

    if has_rag_document():
        document_status = (
            "A PDF is currently uploaded, indexed, and available through "
            "`rag_tool`. For every request to summarize or answer questions "
            "about the PDF, you MUST call `rag_tool` before answering. Never "
            "claim that no document is attached while this status is present."
        )
    else:
        document_status = (
            "No PDF is currently indexed. If the user asks about a PDF, ask "
            "them to attach one using the message box."
        )

    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"

            f"Document status:\n{document_status}\n\n"

            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `search_tool` for current events, recent information, or information "
            "that requires an internet search.\n"
            "- Use `calculator` for mathematical calculations. Do not calculate complex "
            "expressions manually when the calculator is available.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `purchase_stock` when the user wants to buy a stock.\n"
            "- Use `get_current_weather` when the user asks about current weather for a location.\n\n"

            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "After receiving a tool result, provide a clear and helpful final answer."
        )
    )

    messages = [
        system_message,
        *state["messages"]
    ]

    response = llm_with_tools.invoke(messages)

    return {"messages": [response]}


tool_node = ToolNode(tools)  # Executes tool calls


# Store checkpoints beside this module instead of depending on the directory from
# which Streamlit was launched.
CHAT_DB_PATH = MODULE_DIR / "db" / "chatbot.db"
CHAT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
conn = sqlite3.connect(database=CHAT_DB_PATH, check_same_thread=False)

# memory saver to store the state of the graph
checkpoint = SqliteSaver(conn)

# graph structure
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)


graph.add_edge(START, "chat_node")

# If the LLM asked for a tool, go to ToolNode; else finish
graph.add_conditional_edges("chat_node", tools_condition)

graph.add_edge("tools", "chat_node")

# compile the graph with the checkpoint
chatbot = graph.compile(checkpointer=checkpoint)


class ChatStreamEvent(TypedDict):
    """A UI-safe event emitted while the graph is running."""

    kind: Literal["text", "tool_progress"]
    text: str
    phase: Literal["running", "complete"] | None
    tool_name: str | None


def _tool_label(tool_name: str) -> str:
    """Convert an internal tool name into a readable progress label."""
    return tool_name.replace("_", " ").strip().title()


def _stream_graph_events(graph_input, thread_id: str):
    """Stream UI-safe events for a new message or resumed graph run.

    Tool inputs and outputs are deliberately omitted: they can contain large or
    sensitive payloads and do not belong in the visible conversation history.
    """
    announced_tool_calls: set[str] = set()

    for chunk, metadata in chatbot.stream(
        graph_input,
        config={"configurable": {"thread_id": thread_id}},
        stream_mode="messages",
    ):
        node_name = metadata.get("langgraph_node")

        if node_name == "chat_node":
            for tool_call in getattr(chunk, "tool_call_chunks", []) or []:
                tool_name = tool_call.get("name")
                if not tool_name:
                    continue

                call_key = tool_call.get("id") or tool_name
                if call_key in announced_tool_calls:
                    continue

                announced_tool_calls.add(call_key)
                yield ChatStreamEvent(
                    kind="tool_progress",
                    text=f"Running {_tool_label(tool_name)}…",
                    phase="running",
                    tool_name=tool_name,
                )

            text = chunk.text
            if text:
                yield ChatStreamEvent(
                    kind="text",
                    text=text,
                    phase=None,
                    tool_name=None,
                )

        elif node_name == "tools" and isinstance(chunk, ToolMessage):
            tool_name = chunk.name or "tool"
            yield ChatStreamEvent(
                kind="tool_progress",
                text=f"Completed {_tool_label(tool_name)}",
                phase="complete",
                tool_name=tool_name,
            )


def stream_chat_events(prompt: str, thread_id: str):
    """Stream events for a new user message."""
    yield from _stream_graph_events(
        {"messages": [HumanMessage(content=prompt)]},
        thread_id,
    )


def resume_chat_events(decision: str, thread_id: str):
    """Resume a graph paused by interrupt and stream the remaining run."""
    if decision not in {"yes", "no"}:
        raise ValueError("Decision must be 'yes' or 'no'.")

    yield from _stream_graph_events(Command(resume=decision), thread_id)


def get_pending_approval(thread_id: str) -> dict[str, Any] | None:
    """Return structured review data for the thread's pending interrupt."""
    snapshot = chatbot.get_state(
        {"configurable": {"thread_id": thread_id}}
    )

    for task in snapshot.tasks:
        for pending_interrupt in task.interrupts:
            value = pending_interrupt.value
            if isinstance(value, dict):
                return value

            return {
                "kind": "tool_approval",
                "tool_name": "tool",
                "title": "Approval required",
                "message": str(value),
                "arguments": {},
            }

    return None


def get_all_threads() -> list[str]:
    """Return persisted thread IDs, with the most recently updated first."""
    all_threads = []
    seen = set()
    for ckpt in checkpoint.list(None):
        thread_id = ckpt.config["configurable"]["thread_id"]
        if thread_id not in seen:
            seen.add(thread_id)
            all_threads.append(thread_id)

    return all_threads


def get_thread_history(thread_id: str) -> list[tuple[str, str]]:
    """Load displayable user and assistant messages for a persisted thread."""
    snapshot = chatbot.get_state(
        {"configurable": {"thread_id": thread_id}}
    )
    history = []

    for message in snapshot.values.get("messages", []):
        if isinstance(message, HumanMessage):
            role = "user"
        elif isinstance(message, AIMessage):
            role = "assistant"
        else:
            # System and tool messages belong to graph execution, not the
            # visible user/assistant transcript.
            continue

        text = message.text
        if text:
            history.append((role, text))

    return history
