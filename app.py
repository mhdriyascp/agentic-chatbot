import logging
from collections.abc import Iterator
from uuid import uuid4

import streamlit as st
from langchain_core.messages import HumanMessage

from agentic_chatbot_backend import chatbot

logger = logging.getLogger(__name__)


def start_new_chat() -> None:
    """Start a fresh LangGraph thread and clear the visible chat history."""
    st.session_state.thread_id = uuid4().hex
    st.session_state.chat_history = []


def stream_reply(prompt: str, thread_id: str) -> Iterator[str]:
    """Yield text chunks from the chat node as the model generates them."""
    for chunk, metadata in chatbot.stream(
        {"messages": [HumanMessage(content=prompt)]},
        config={"configurable": {"thread_id": thread_id}},
        stream_mode="messages",
    ):
        # Only display output from the node that produces the chat reply.
        if metadata.get("langgraph_node") != "chat_node":
            continue

        text = chunk.text
        if text:
            yield text


st.set_page_config(page_title="LangGraph Chat", page_icon="💬")
st.title("LangGraph Chat")

# Streamlit reruns this script after interactions. Session state keeps the
# same thread ID and visible transcript across those reruns.
if "thread_id" not in st.session_state:
    start_new_chat()

st.sidebar.button("New chat", on_click=start_new_chat)

# Restore the visible transcript before accepting the next message.
for role, content in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(content)

prompt = (st.chat_input("Type a message") or "").strip()

if prompt:
    # Keep the user's message visible on later reruns even if streaming fails.
    st.session_state.chat_history.append(("user", prompt))

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            # Display chunks live and collect the complete reply for history.
            reply = st.write_stream(stream_reply(prompt, st.session_state.thread_id))
        except Exception:
            logger.exception("Chatbot streaming failed")
            st.error(
                "Could not generate a reply. Check that Ollama is running "
                "and your configured model is available."
            )
        else:
            if not reply or not reply.strip():
                reply = "The model returned no text."
                st.markdown(reply)

            st.session_state.chat_history.append(("assistant", reply))
