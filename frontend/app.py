"""Streamlit chat interface for document and conversational-memory RAG."""

import requests
import streamlit as st

API_URL = "http://localhost:8000"
REQUEST_TIMEOUT = 180

st.set_page_config(page_title="Agentic RAG", page_icon="🤖", layout="wide")
st.title("🤖 Agentic RAG")
st.caption("Ask about your documents or recall information from earlier conversations.")


def api_request(method: str, path: str, **kwargs):
    response = requests.request(
        method,
        f"{API_URL}{path}",
        timeout=kwargs.pop("timeout", 20),
        **kwargs,
    )
    if response.status_code >= 400:
        detail = response.json().get("detail", "Unknown API error")
        raise RuntimeError(detail)
    return response


def load_conversations() -> list[dict]:
    return api_request("GET", "/conversations").json()


def load_messages(conversation_id: str) -> list[dict]:
    return api_request(
        "GET",
        f"/conversations/{conversation_id}/messages",
    ).json()


def new_conversation() -> str:
    conversation = api_request(
        "POST",
        "/conversations",
        json={"title": "New conversation"},
    ).json()
    return conversation["id"]


def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("Sources"):
        for source in sources:
            label = source["citation_id"]
            if source["source_type"] == "document":
                origin = source.get("filename") or "document"
            else:
                origin = f"{source.get('role', 'unknown')} message"
            st.markdown(f"**[{label}] {origin} — relevance {source['score']:.1f}/5**")
            st.caption(source["excerpt"])


st.session_state.setdefault("conversation_id", None)

with st.sidebar:
    st.header("Conversations")
    try:
        conversations = load_conversations()
        if st.button("＋ New chat", use_container_width=True):
            st.session_state.conversation_id = new_conversation()
            st.rerun()

        options = [conversation["id"] for conversation in conversations]
        labels = {
            conversation["id"]: (
                f"{conversation['title']} ({conversation['message_count']})"
            )
            for conversation in conversations
        }
        current_id = st.session_state.conversation_id
        selected_index = options.index(current_id) if current_id in options else None
        selected_id = st.selectbox(
            "History",
            options,
            index=selected_index,
            format_func=lambda conversation_id: labels[conversation_id],
            placeholder="Start a new conversation",
        )
        if selected_id and selected_id != current_id:
            st.session_state.conversation_id = selected_id
            st.rerun()

        if current_id and st.button("Delete current chat", use_container_width=True):
            api_request("DELETE", f"/conversations/{current_id}")
            st.session_state.conversation_id = None
            st.rerun()
    except requests.exceptions.ConnectionError:
        st.error("Backend unavailable. Start FastAPI on port 8000.")
        conversations = []
    except (requests.RequestException, RuntimeError) as exc:
        st.error(str(exc))
        conversations = []

    st.divider()
    st.caption(
        "Document chunks and completed chat turns are searched together. "
        "Prior assistant messages are treated as lower-trust context."
    )


conversation_id = st.session_state.conversation_id
if conversation_id:
    try:
        for message in load_messages(conversation_id):
            if message["status"] != "completed":
                continue
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    except (requests.RequestException, RuntimeError) as exc:
        st.error(f"Unable to load conversation: {exc}")
else:
    st.info("Start chatting below. Your completed conversations will become searchable memory.")


question = st.chat_input("Ask a question about your documents or past conversations")
if question:
    with st.chat_message("user"):
        st.markdown(question)

    request_body = {"question": question}
    if conversation_id:
        request_body["conversation_id"] = conversation_id

    with (
        st.chat_message("assistant"),
        st.spinner("Retrieving, grading, and checking the answer..."),
    ):
            try:
                response = api_request(
                    "POST",
                    "/ask",
                    json=request_body,
                    timeout=REQUEST_TIMEOUT,
                ).json()
                st.session_state.conversation_id = response["conversation_id"]
                st.markdown(response["answer"])
                show_sources(response["sources"])
                st.caption(
                    f"Relevance {response['relevance_score']:.2f}/5 · "
                    f"retrieval attempts {response['retrieval_attempt_count']} · "
                    f"grounding retries {response['grounding_retry_count']} · "
                    f"grounded {'yes' if response['is_grounded'] else 'no'}"
                )
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to the backend API on port 8000.")
            except requests.exceptions.Timeout:
                st.error("The request timed out. Check backend logs and try again.")
            except (requests.RequestException, RuntimeError) as exc:
                st.error(str(exc))
