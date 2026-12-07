import math
import os
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import requests
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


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
tools = [search_tool,calculator, get_stock_price,get_current_weather]

# Make the LLM tool-aware
llm_with_tools = llm_model.bind_tools(tools)

class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]


# graph nodes
def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

tool_node = ToolNode(tools)  # Executes tool calls


# Store checkpoints beside this module instead of depending on the directory from
# which Streamlit was launched.
DB_PATH = Path(__file__).resolve().parent / "db" / "chatbot.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
conn = sqlite3.connect(database=DB_PATH, check_same_thread=False)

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


def stream_chat_events(prompt: str, thread_id: str):
    """Stream assistant text and user-facing tool progress from the graph.

    Tool inputs and outputs are deliberately omitted: they can contain large or
    sensitive payloads and do not belong in the visible conversation history.
    """
    announced_tool_calls: set[str] = set()

    for chunk, metadata in chatbot.stream(
        {"messages": [HumanMessage(content=prompt)]},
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
