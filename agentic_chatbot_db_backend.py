import os
import sqlite3
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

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

llm_model = get_llm(model_name="ollama", temperature=0.0)


class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    #take user query from state
    messages = state['messages']
    # send to llm
    response = llm_model.invoke(messages)
    # response store state
    return {'messages': [response]}


# Store checkpoints beside this module instead of depending on the directory from
# which Streamlit was launched.
DB_PATH = Path(__file__).resolve().parent / "db" / "chatbot.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
conn = sqlite3.connect(database=DB_PATH, check_same_thread=False)

# memory saver to store the state of the graph
checkpoint = SqliteSaver(conn)

graph = StateGraph(ChatState)

# add nodes
graph.add_node('chat_node', chat_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

# compile the graph with the checkpoint
chatbot = graph.compile(checkpointer=checkpoint)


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
