import logging
import os
import tempfile
from collections.abc import Iterator
from uuid import uuid4

import streamlit as st

from agentic_chatbot_hitl_backend import (
    get_all_threads,
    get_pending_approval,
    get_thread_history,
    ingest_rag_document,
    resume_chat_events,
    stream_chat_events,
)

logger = logging.getLogger(__name__)
CHAT_TITLE_MAX_LENGTH = 38
TOOL_ACTIVITY_LABELS = {
    "rag_tool": (
        "Searching uploaded documents…",
        "Searched uploaded documents",
    ),
    "search_tool": ("Searching the web…", "Searched the web"),
    "tavily_search": ("Searching the web…", "Searched the web"),
    "calculator": ("Calculating…", "Ran a calculation"),
    "get_stock_price": ("Checking the market…", "Checked the market"),
    "purchase_stock": ("Preparing stock purchase…", "Processed stock purchase"),
    "get_current_weather": ("Checking the weather…", "Checked the weather"),
}


def ingest_uploaded_pdf(uploaded_file) -> None:
    """Save an uploaded PDF temporarily and add it to the RAG index."""
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".pdf",
            delete=False,
        ) as temporary_file:
            temporary_file.write(uploaded_file.getbuffer())
            temporary_path = temporary_file.name

        ingest_rag_document(temporary_path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def start_new_chat() -> None:
    """Start a fresh LangGraph thread and clear the visible transcript."""
    st.session_state.thread_id = uuid4().hex
    st.session_state.chat_history = []


def load_chat(thread_id: str) -> None:
    """Restore the transcript for a saved LangGraph thread."""
    history = get_thread_history(thread_id)
    st.session_state.thread_id = thread_id
    st.session_state.chat_history = history


def get_chat_title(thread_id: str) -> str:
    """Build a compact sidebar title from the chat's first user message."""
    history = get_thread_history(thread_id)
    first_prompt = next(
        (content for role, content in history if role == "user"),
        "New conversation",
    )
    title = " ".join(first_prompt.split())

    if len(title) <= CHAT_TITLE_MAX_LENGTH:
        return title

    return f"{title[: CHAT_TITLE_MAX_LENGTH - 1].rstrip()}…"


def get_tool_activity_label(tool_name: str, phase: str) -> str:
    """Return a concise, user-facing label for a tool event."""
    labels = TOOL_ACTIVITY_LABELS.get(tool_name)
    if labels:
        return labels[1] if phase == "complete" else labels[0]

    readable_name = tool_name.replace("_", " ").strip().title()
    if phase == "complete":
        return f"Used {readable_name}"
    return f"Using {readable_name}…"


def stream_reply(
    events,
    status,
    activity: dict,
) -> Iterator[str]:
    """Show tool activity and yield assistant text as it arrives."""
    stage = "thinking"

    for event in events:
        if event["kind"] == "tool_progress":
            tool_name = event["tool_name"] or "tool"
            label = get_tool_activity_label(tool_name, event["phase"])

            if event["phase"] == "running":
                status.update(
                    label=label,
                    state="running",
                    expanded=True,
                )
                stage = "tools"
            else:
                activity["completed"].append(label)
                status.write(f"✓ {label}")
            continue

        text = event["text"]
        if not text:
            continue

        if stage != "writing":
            if activity["completed"]:
                completed_count = len(activity["completed"])
                summary = (
                    activity["completed"][0]
                    if completed_count == 1
                    else f"Used {completed_count} tools"
                )
                activity["summary"] = summary
                status.update(
                    label=summary,
                    state="complete",
                    expanded=False,
                )
            else:
                status.update(
                    label="Writing answer…",
                    state="running",
                    expanded=False,
                )
            stage = "writing"

        yield text


def render_pending_approval(approval: dict) -> None:
    """Render and resolve the active LangGraph tool interrupt."""
    arguments = approval.get("arguments", {})
    symbol = arguments.get("symbol", "Unknown")
    quantity = arguments.get("quantity", "Unknown")

    with st.chat_message("assistant", avatar="🛡️"):
        with st.container(border=True):
            st.markdown(f"#### {approval.get('title', 'Approval required')}")
            st.warning(approval.get("message", "A tool is waiting for approval."))
            st.markdown(
                f"**Tool:** `purchase_stock`  \n"
                f"**Symbol:** `{symbol}`  \n"
                f"**Quantity:** `{quantity}`"
            )
            if notice := approval.get("notice"):
                st.caption(notice)

            approve_column, decline_column = st.columns(2)
            approved = approve_column.button(
                "Approve",
                type="primary",
                icon="✅",
                use_container_width=True,
                key=f"approve-{st.session_state.thread_id}",
            )
            declined = decline_column.button(
                "Decline",
                icon="❌",
                use_container_width=True,
                key=f"decline-{st.session_state.thread_id}",
            )

            if not approved and not declined:
                st.caption("The workflow is paused. Review the request to continue.")
                return

            decision = "yes" if approved else "no"
            action = "Approving" if approved else "Declining"
            progress = st.status(
                f"{action} request…",
                state="running",
                expanded=False,
            )
            activity = {"completed": [], "summary": None}

            try:
                reply = st.write_stream(
                    stream_reply(
                        resume_chat_events(
                            decision,
                            st.session_state.thread_id,
                        ),
                        progress,
                        activity,
                    )
                )
            except Exception:
                logger.exception("Could not resume HITL workflow")
                progress.update(
                    label="Could not resume workflow",
                    state="error",
                    expanded=True,
                )
                st.error("The decision was not applied. Please try again.")
                return

            if reply and reply.strip():
                st.session_state.chat_history.append(("assistant", reply))

            progress.update(
                label=(
                    "Request approved"
                    if approved
                    else "Request declined"
                ),
                state="complete",
                expanded=False,
            )
            st.rerun()


st.set_page_config(page_title="LangGraph Chat", page_icon="💬")
st.title("LangGraph Chat")

# Session state keeps the active thread and transcript across reruns.
if "thread_id" not in st.session_state:
    start_new_chat()

st.sidebar.button("New chat", on_click=start_new_chat, use_container_width=True)

st.sidebar.divider()
st.sidebar.subheader("Document knowledge")
if document_name := st.session_state.get("rag_document_name"):
    st.sidebar.caption(f"Active document: {document_name}")
else:
    st.sidebar.caption("Attach a PDF from the message box.")

saved_threads = get_all_threads()
if saved_threads:
    st.sidebar.subheader("Saved chats")
    for saved_thread_id in saved_threads:
        is_current = saved_thread_id == st.session_state.thread_id
        title = get_chat_title(saved_thread_id)
        label = f"{'✓ ' if is_current else ''}{title}"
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

pending_approval = get_pending_approval(st.session_state.thread_id)
if pending_approval is not None:
    render_pending_approval(pending_approval)

submission = st.chat_input(
    (
        "Approve or decline the pending request above"
        if pending_approval is not None
        else "Type a message"
    ),
    accept_file=True,
    file_type=["pdf"],
    max_upload_size=50,
    disabled=pending_approval is not None,
)

if submission is not None:
    prompt = submission.text.strip()
    uploaded_pdf = submission.files[0] if submission.files else None

    if uploaded_pdf is not None and not prompt:
        prompt = "Summarize the uploaded document."

    user_content = prompt
    if uploaded_pdf is not None:
        attachment = f"📎 **{uploaded_pdf.name}**"
        user_content = f"{attachment}\n\n{prompt}" if prompt else attachment

    # Keep the user's message visible on reruns if streaming fails.
    st.session_state.chat_history.append(("user", user_content))

    with st.chat_message("user"):
        st.markdown(user_content)

    with st.chat_message("assistant"):
        initial_status = (
            "Reading and indexing PDF…"
            if uploaded_pdf is not None
            else "Thinking…"
        )
        progress = st.status(initial_status, state="running", expanded=False)
        activity = {"completed": [], "summary": None}
        processing_document = uploaded_pdf is not None

        try:
            if uploaded_pdf is not None:
                ingest_uploaded_pdf(uploaded_pdf)
                st.session_state.rag_document_name = uploaded_pdf.name
                processing_document = False
                progress.update(
                    label="Document ready · Thinking…",
                    state="running",
                    expanded=False,
                )

            reply = st.write_stream(
                stream_reply(
                    stream_chat_events(
                        prompt,
                        st.session_state.thread_id,
                    ),
                    progress,
                    activity,
                )
            )
        except Exception:
            logger.exception("RAG request failed")
            progress.update(
                label=(
                    "Document processing failed"
                    if processing_document
                    else "Request failed"
                ),
                state="error",
                expanded=True,
            )
            if processing_document:
                st.error(
                    "Could not process this PDF. Make sure it is a valid, "
                    "text-readable PDF and try again."
                )
            else:
                st.error(
                    "Could not generate a reply. Check your model and tool "
                    "configuration, then try again."
                )
        else:
            pending_approval = get_pending_approval(
                st.session_state.thread_id
            )

            if pending_approval is not None:
                if reply and reply.strip():
                    st.session_state.chat_history.append(
                        ("assistant", reply)
                    )
                progress.update(
                    label="Approval required",
                    state="complete",
                    expanded=False,
                )
                st.rerun()
            elif reply and reply.strip():
                progress.update(
                    label=activity["summary"] or "Response ready",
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
