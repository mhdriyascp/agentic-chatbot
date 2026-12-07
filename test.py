from langchain_core.messages import HumanMessage

from agentic_chatbot_backend import chatbot

response_chunks = chatbot.stream(
    {"messages": [HumanMessage(content="write a blog about the benefits of ai in healthcare")]},
    config={"configurable": {"thread_id": "test_thread"}},
    stream_mode="messages",
)

for chunk, metadata in response_chunks:
    if metadata.get("langgraph_node") == "chat_node":
        print(chunk.text, end="", flush=True)