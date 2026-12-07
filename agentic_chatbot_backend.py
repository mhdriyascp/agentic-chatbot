import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

def get_llm(model_name: str = "ollama", temperature: float = 0.0):
    """ Returns the appropriate LLM based on the model_name parameter. """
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


class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]
    
    
def chat_node(state: ChatState):
    #take user query from state
    messages = state['messages']
    # send to llm
    response = llm_model.invoke(messages)
    # response store state
    return {'messages': [response]}


# memory saver to store the state of the graph
checkpoint = MemorySaver()

graph = StateGraph(ChatState)

# add nodes
graph.add_node('chat_node', chat_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_edge('chat_node', END)

# compile the graph with the checkpoint
chatbot = graph.compile(checkpointer=checkpoint)