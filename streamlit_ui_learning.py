"""
CocktailGPT - Learning Agent UI
Modern Streamlit interface with conversation memory and feedback loops
"""
import streamlit as st
import requests
import uuid
from datetime import datetime
from typing import Dict, List
from database import db

# ========== Configuration ==========
API_URL = "http://localhost:8000"  # Update if deployed

st.set_page_config(
    page_title="CocktailGPT Learning Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========== Session State Initialization ==========
if "session_id" not in st.session_state:
    st.session_state.session_id = f"session_{uuid.uuid4().hex[:12]}"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "message_ids" not in st.session_state:
    st.session_state.message_ids = {}  # Map message index to DB message_id

if "show_analytics" not in st.session_state:
    st.session_state.show_analytics = False

if "selected_conversation" not in st.session_state:
    st.session_state.selected_conversation = None


# ========== Helper Functions ==========
def send_message(question: str) -> Dict:
    """Send message to API and get response."""
    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={
                "question": question,
                "session_id": st.session_state.session_id
            },
            timeout=30
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


def send_feedback(message_id: int, rating: int):
    """Send rating feedback to API."""
    try:
        response = requests.post(
            f"{API_URL}/feedback/rating",
            json={"message_id": message_id, "rating": rating}
        )
        response.raise_for_status()
        return True
    except Exception as e:
        st.error(f"Feedback error: {e}")
        return False


def send_correction(message_id: int, correction: str, reason: str = ""):
    """Send correction feedback to API."""
    try:
        response = requests.post(
            f"{API_URL}/feedback/correction",
            json={
                "message_id": message_id,
                "correction": correction,
                "reason": reason
            }
        )
        response.raise_for_status()
        return True
    except Exception as e:
        st.error(f"Correction error: {e}")
        return False


def rate_source(message_id: int, source_name: str, rating: int):
    """Rate a source's helpfulness."""
    try:
        response = requests.post(
            f"{API_URL}/feedback/source-rating",
            json={
                "message_id": message_id,
                "source_name": source_name,
                "rating": rating
            }
        )
        response.raise_for_status()
        return True
    except Exception as e:
        st.error(f"Source rating error: {e}")
        return False


def load_conversation(session_id: str):
    """Load a conversation from history."""
    try:
        response = requests.get(f"{API_URL}/conversations/{session_id}")
        response.raise_for_status()
        data = response.json()
        if data["status"] == "ok":
            conv = data["conversation"]
            messages = conv["messages"]

            # Reset current conversation
            st.session_state.session_id = session_id
            st.session_state.messages = []
            st.session_state.message_ids = {}

            # Load messages
            for i, msg in enumerate(messages):
                st.session_state.messages.append({
                    "role": msg["role"],
                    "content": msg["content"],
                    "sources": msg.get("sources", [])
                })
                st.session_state.message_ids[i] = msg["id"]

            st.success(f"Loaded conversation: {conv.get('title', session_id)}")
            st.rerun()
    except Exception as e:
        st.error(f"Error loading conversation: {e}")


def new_conversation():
    """Start a new conversation."""
    st.session_state.session_id = f"session_{uuid.uuid4().hex[:12]}"
    st.session_state.messages = []
    st.session_state.message_ids = {}
    st.rerun()


# ========== Sidebar ==========
with st.sidebar:
    st.title("🧠 CocktailGPT")
    st.caption("Learning Agent")

    st.divider()

    # Session info
    st.subheader("Current Session")
    st.text(st.session_state.session_id[:20] + "...")
    if st.button("🆕 New Conversation", use_container_width=True):
        new_conversation()

    st.divider()

    # Navigation
    st.subheader("Navigation")
    show_chat = st.button("💬 Chat", use_container_width=True, type="primary" if not st.session_state.show_analytics else "secondary")
    show_analytics = st.button("📊 Analytics", use_container_width=True, type="primary" if st.session_state.show_analytics else "secondary")

    if show_chat:
        st.session_state.show_analytics = False
        st.rerun()
    if show_analytics:
        st.session_state.show_analytics = True
        st.rerun()

    st.divider()

    # Conversation history
    st.subheader("Recent Conversations")
    try:
        conversations = db.list_conversations(limit=10)
        for conv in conversations:
            title = conv.get("title") or f"Session {conv['session_id'][:12]}"
            msg_count = conv.get("message_count", 0)
            if st.button(
                f"{title} ({msg_count} msgs)",
                key=f"conv_{conv['id']}",
                use_container_width=True
            ):
                load_conversation(conv["session_id"])
    except Exception as e:
        st.error(f"Error loading history: {e}")


# ========== Main Content ==========

if st.session_state.show_analytics:
    # ========== Analytics Dashboard ==========
    st.title("📊 Analytics Dashboard")

    try:
        response = requests.get(f"{API_URL}/analytics?days=7")
        response.raise_for_status()
        data = response.json()

        if data["status"] == "ok":
            summary = data["summary"]
            top_sources = data["top_sources"]
            knowledge_gaps = data["knowledge_gaps"]

            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Conversations (7d)", summary["total_conversations"])
            with col2:
                st.metric("Messages (7d)", summary["total_messages"])
            with col3:
                avg_rating = summary.get("avg_rating")
                if avg_rating:
                    st.metric("Avg Rating", f"{avg_rating:.2f}/5")
                else:
                    st.metric("Avg Rating", "N/A")
            with col4:
                st.metric("Knowledge Gaps", summary["unresolved_knowledge_gaps"])

            st.divider()

            # Two columns for detailed analytics
            col_left, col_right = st.columns(2)

            with col_left:
                st.subheader("🏆 Top Sources")
                if top_sources:
                    for source in top_sources:
                        with st.expander(f"{source['source_name']} ({source['avg_rating']:.2f} avg)"):
                            st.write(f"**Usage:** {source['usage_count']} times")
                            st.write(f"**Helpful:** {source['helpful_count']} times")
                            st.progress(max(0, min(1, (source['avg_rating'] + 1) / 2)))
                else:
                    st.info("No source ratings yet")

            with col_right:
                st.subheader("🔍 Knowledge Gaps")
                if knowledge_gaps:
                    for gap in knowledge_gaps[:10]:
                        with st.expander(f"Priority {gap['priority']}: {gap['question'][:50]}..."):
                            st.write(f"**Question:** {gap['question']}")
                            st.write(f"**Created:** {gap['created_at']}")
                            if gap.get('user_feedback'):
                                st.write(f"**Feedback:** {gap['user_feedback']}")
                            if st.button("Mark Resolved", key=f"resolve_{gap['id']}"):
                                try:
                                    requests.post(f"{API_URL}/learning/resolve-gap/{gap['id']}")
                                    st.success("Marked as resolved!")
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Error: {e}")
                else:
                    st.success("No unresolved knowledge gaps! 🎉")

    except Exception as e:
        st.error(f"Error loading analytics: {e}")

else:
    # ========== Chat Interface ==========
    st.title("🍸 CocktailGPT Learning Agent")
    st.caption("Ask me anything about cocktails, flavors, and food science. I learn from your feedback!")

    # Display chat history
    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            # Show sources for assistant messages
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📚 Sources"):
                    for source in msg["sources"]:
                        st.markdown(f"- {source}")

            # Feedback buttons for assistant messages
            if msg["role"] == "assistant" and i in st.session_state.message_ids:
                message_id = st.session_state.message_ids[i]

                st.divider()

                # Rating buttons
                col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 2])
                with col1:
                    if st.button("👍", key=f"up_{i}"):
                        if send_feedback(message_id, 5):
                            st.success("Thanks for the feedback!")
                with col2:
                    if st.button("👎", key=f"down_{i}"):
                        if send_feedback(message_id, 1):
                            st.warning("Sorry about that. Please submit a correction below!")

                # Correction form
                with st.expander("✏️ Submit Correction"):
                    with st.form(key=f"correction_form_{i}"):
                        correction = st.text_area("Better answer:", key=f"correction_text_{i}")
                        reason = st.text_input("Why? (optional)", key=f"correction_reason_{i}")
                        if st.form_submit_button("Submit Correction"):
                            if correction:
                                if send_correction(message_id, correction, reason):
                                    st.success("Correction submitted! I'll learn from this.")
                            else:
                                st.warning("Please provide a correction")

                # Source rating
                if msg.get("sources"):
                    with st.expander("⭐ Rate Sources"):
                        for source in msg["sources"]:
                            col_src1, col_src2, col_src3, col_src4 = st.columns([3, 1, 1, 1])
                            with col_src1:
                                st.text(source[:40] + "..." if len(source) > 40 else source)
                            with col_src2:
                                if st.button("👍", key=f"src_up_{i}_{source}"):
                                    rate_source(message_id, source, 1)
                                    st.success("✓")
                            with col_src3:
                                if st.button("👎", key=f"src_down_{i}_{source}"):
                                    rate_source(message_id, source, -1)
                                    st.success("✓")

    # Chat input
    user_input = st.chat_input("Ask your question...")

    if user_input:
        # Add user message to UI
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.markdown(user_input)

        # Get response from API
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response_data = send_message(user_input)

                if response_data:
                    answer = response_data.get("response", "")
                    sources = response_data.get("sources", [])
                    message_id = response_data.get("message_id")

                    # Extract answer without sources block
                    if "\n\n📚 Sources:" in answer:
                        answer = answer.split("\n\n📚 Sources:")[0].strip()

                    st.markdown(answer)

                    if sources:
                        with st.expander("📚 Sources"):
                            for source in sources:
                                st.markdown(f"- {source}")

                    # Add to session state
                    msg_index = len(st.session_state.messages)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                    st.session_state.message_ids[msg_index] = message_id

                    st.rerun()

    # Help text
    with st.expander("ℹ️ How to help me learn"):
        st.markdown("""
        **I'm a learning agent!** Help me improve by:
        - 👍 **Thumbs up** when I give a good answer
        - 👎 **Thumbs down** when I miss the mark
        - ✏️ **Submit corrections** so I learn the right answer
        - ⭐ **Rate sources** to help me understand which references are most helpful

        Your feedback directly improves my knowledge base and helps me answer future questions better!
        """)
