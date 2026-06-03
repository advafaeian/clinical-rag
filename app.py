"""
ui/app.py
──────────
Streamlit study guide UI for DermRAG.

Features:
  • Chat-style Q&A interface
  • Source citations with expandable passages
  • Session history
  • Sample board exam questions sidebar

Run:
    streamlit run ui/app.py
"""

import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from pipeline.rag_pipeline import DermRAGPipeline, RAGResponse

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DermRAG — Board Study Guide",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .stChatMessage { border-radius: 12px; }
    .source-badge {
        display: inline-block;
        background: #1e3a5f;
        color: #90caf9;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.75rem;
        margin: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─── Pipeline (cached — loaded once) ──────────────────────────────────────────
@st.cache_resource(show_spinner="Loading DermRAG pipeline…")
def get_pipeline() -> DermRAGPipeline:
    return DermRAGPipeline.from_existing_index()


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🩺 DermRAG")
    st.caption("Dermatology Board Exam Study Guide")
    st.divider()

    st.subheader("📋 Sample Questions")
    sample_questions = [
        "What are the diagnostic criteria for psoriasis?",
        "Describe the treatment ladder for atopic dermatitis.",
        "What is the Auspitz sign and what disease is it associated with?",
        "Explain the pathophysiology of pemphigus vulgaris.",
        "What are the types of cutaneous lupus and their features?",
        "Describe the ABCDE criteria for melanoma.",
        "What is the difference between SJS and TEN?",
        "What is the first-line treatment for tinea capitis?",
        "What are the subtypes of rosacea?",
        "Explain the VDRL vs FTA-ABS tests for syphilis.",
    ]

    for q in sample_questions:
        if st.button(q, use_container_width=True, key=f"sample_{q[:20]}"):
            st.session_state.prefill_question = q

    st.divider()
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by LlamaParse · LlamaIndex · Gemini 2.5 Flash · ChromaDB")


# ─── Main area ────────────────────────────────────────────────────────────────
st.title("Dermatology Board Exam Study Guide")
st.caption(
    "Ask any dermatology question. Answers are grounded in your textbooks with citations."
)

# Initialise session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "prefill_question" not in st.session_state:
    st.session_state.prefill_question = ""

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📚 Sources & Passages", expanded=False):
                for node_info in msg["sources"]:
                    st.markdown(
                        f'<span class="source-badge">{node_info["label"]}</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(node_info["text"][:500] + "…")
                    st.divider()

# Chat input
prefill = st.session_state.pop("prefill_question", "")
user_input = st.chat_input(
    placeholder="Ask a board exam question…",
    key="chat_input",
)

# Handle prefill (sidebar button clicked)
if prefill and not user_input:
    user_input = prefill

if user_input:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching textbooks and composing answer…"):
            try:
                pipeline = get_pipeline()
                rag_resp: RAGResponse = pipeline.query(user_input)

                st.markdown(rag_resp.answer)

                # Build source info for expander
                source_info = []
                for node in rag_resp.source_nodes:
                    source_info.append(
                        {
                            "label": node.node.metadata.get(
                                "display_source", "Unknown"
                            ),
                            "text": node.node.get_content().strip(),
                            "score": round(node.score or 0, 3),
                        }
                    )

                with st.expander("📚 Sources & Passages", expanded=False):
                    for info in source_info:
                        st.markdown(
                            f'<span class="source-badge">{info["label"]}</span> '
                            f'<span style="color: grey; font-size:0.75rem;">score: {info["score"]}</span>',
                            unsafe_allow_html=True,
                        )
                        st.caption(info["text"][:500] + "…")
                        st.divider()

                # Persist to history
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": rag_resp.answer,
                        "sources": source_info,
                    }
                )

            except RuntimeError as e:
                error_msg = (
                    f"⚠️ **Pipeline error:** {e}\n\n"
                    "Make sure you've run `python ingest.py` first."
                )
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )
