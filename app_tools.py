import logging
from collections.abc import Iterator
from uuid import uuid4

import streamlit as st

from agentic_chatbot_tool_backend import (
    get_all_threads,
    get_thread_history,
    stream_chat_events,
)

logger = logging.getLogger(__name__)


def start_new_chat() -> None:
    """Start a fresh LangGraph thread and clear the visible transcript."""
    st.session_state.thread_id = uuid4().hex
    st.session_state.chat_history = []


def load_chat(thread_id: str) -> None:
    """Restore the transcript for a saved LangGraph thread."""
    history = get_thread_history(thread_id)
    st.session_state.thread_id = thread_id
    st.session_state.chat_history = history


def stream_reply(prompt: str, thread_id: str, status) -> Iterator[str]:
    """Show tool activity and yield assistant text as it arrives."""
    stage = "thinking"

    for event in stream_chat_events(prompt, thread_id):
        if event["kind"] == "tool_progress":
            if stage != "tools":
                status.update(
                    label="Using tools…",
                    state="running",
                    expanded=True,
                )
                stage = "tools"

            icon = "✓" if event["phase"] == "complete" else "→"
            status.text(f"{icon}  {event['text']}")
            continue

        text = event["text"]
        if not text:
            continue

        if stage != "writing":
            status.update(
                label="Writing answer…",
                state="running",
                expanded=False,
            )
            stage = "writing"

        yield text


st.set_page_config(page_title="LangGraph Chat", page_icon="💬")
st.title("LangGraph Chat")

# Session state keeps the active thread and transcript across reruns.
if "thread_id" not in st.session_state:
    start_new_chat()

st.sidebar.button("New chat", on_click=start_new_chat, use_container_width=True)

saved_threads = get_all_threads()
if saved_threads:
    st.sidebar.subheader("Saved chats")
    for saved_thread_id in saved_threads:
        is_current = saved_thread_id == st.session_state.thread_id
        label = f"{'✓ ' if is_current else ''}{saved_thread_id[:12]}"
        st.sidebar.button(
            label,
            key=f"load-{saved_thread_id}",
            on_click=load_chat,
            args=(saved_thread_id,),
            disabled=is_current,
            use_container_width=True,
        )

for role, content in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(content)

prompt = (st.chat_input("Type a message") or "").strip()

if prompt:
    # Keep the user's message visible on reruns if streaming fails.
    st.session_state.chat_history.append(("user", prompt))

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        progress = st.status("Thinking…", state="running", expanded=False)

        try:
            reply = st.write_stream(
                stream_reply(prompt, st.session_state.thread_id, progress)
            )
        except Exception:
            logger.exception("Chatbot streaming failed")
            progress.update(
                label="Request failed",
                state="error",
                expanded=True,
            )
            st.error(
                "Could not generate a reply. Check your model and tool "
                "configuration, then try again."
            )
        else:
            if reply and reply.strip():
                progress.update(
                    label="Response ready",
                    state="complete",
                    expanded=False,
                )
            else:
                reply = "The model returned no text."
                progress.update(
                    label="No answer generated",
                    state="complete",
                    expanded=False,
                )
                st.markdown(reply)

            st.session_state.chat_history.append(("assistant", reply))
