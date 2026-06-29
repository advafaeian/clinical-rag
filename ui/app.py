"""
ui/app.py
──────────
Streamlit UI for ClinicalRAG — AI-Powered Physician Assistant.

Features:
  • Provider selector (BGE-M3 / Voyage / Gemini) — shows only indexed ones
  • Chat-style Q&A interface with session history per provider
  • Source citations with expandable passages + rerank score
  • Sample clinical questions sidebar
  • Active embedding provider badge
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

from embeddings.providers  import EmbeddingProvider
from ingestion.indexer     import list_indexed_providers
from pipeline.rag_pipeline import ClinicalRAGPipeline, RAGResponse, LLMProvider
import config.settings as cfg

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClinicalRAG — Physician Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.provider-badge {
    display: inline-block;
    background: #1a3a5c;
    color: #7ec8e3;
    border-radius: 8px;
    padding: 3px 10px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 6px;
}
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
""", unsafe_allow_html=True)


# ─── Provider descriptions ────────────────────────────────────────────────────
PROVIDER_INFO = {
    "bge_m3": {
        "label":   "BGE-M3  (BAAI — Cloudflare Workers AI)",
        "desc":    "1024-dim · multilingual · strong on technical/medical text · no rate limits",
        "color":   "🟢",
    },
    "voyage": {
        "label":   "Voyage AI  (voyage-4-large)",
        "desc":    "2048-dim · best retrieval quality · long-context (32k tokens)",
        "color":   "🔵",
    },
    "gemini": {
        "label":   "Gemini  (gemini-embedding-001)",
        "desc":    "768-dim · Google AI · may hit 429 rate limits on large corpora",
        "color":   "🟡",
    },
}

LLM_INFO = {
    "gemini": {
        "label": "Gemini 2.5 Flash  (Google AI)",
        "desc":  "Fast · multimodal · strong reasoning · requires GEMINI_API_KEY",
        "color": "🟡",
    },
    "deepseek": {
        "label": "DeepSeek-R1-Distill-Qwen-32B  (Cloudflare Workers AI)",
        "desc":  "Open-weight · strong medical reasoning · uses CF_API_TOKEN (same as BGE-M3)",
        "color": "🟠",
    },
}

SAMPLE_QUESTIONS = [
    "What is the first-line treatment for septic shock?",
    "Describe the diagnostic criteria for heart failure with preserved ejection fraction.",
    "What are the contraindications for tPA in ischemic stroke?",
    "Explain the management of diabetic ketoacidosis.",
    "What is the difference between Type 1 and Type 2 MI?",
    "Describe the workup for a pulmonary embolism.",
    "What are the indications for dialysis in acute kidney injury?",
    "Explain the Child-Pugh score and its clinical use.",
    "What is the management of hypertensive emergency vs urgency?",
    "Describe the CURB-65 score for community-acquired pneumonia.",
    "What are the criteria for ICU admission in pancreatitis?",
    "Explain the approach to a patient with undifferentiated shock.",
]


# ─── Cached resources ─────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def get_indexed_providers() -> list[str]:
    return list_indexed_providers()


@st.cache_resource(show_spinner="Loading pipeline…")
def get_pipeline(provider: str, llm_provider: str) -> ClinicalRAGPipeline:
    return ClinicalRAGPipeline.from_existing_index(provider=provider, llm_provider=llm_provider)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🩺 ClinicalRAG")
    st.caption("AI-Powered Physician Assistant")
    st.divider()

    # Provider selector
    st.subheader("⚙️ Embedding Provider")

    indexed = get_indexed_providers()

    if not indexed:
        st.error(
            "No providers indexed yet.\n\n"
            "Run:\n```\npython ingest.py --provider bge_m3\n```"
        )
        st.stop()

    provider_options = {
        p: f"{PROVIDER_INFO[p]['color']}  {PROVIDER_INFO[p]['label']}"
        for p in indexed
        if p in PROVIDER_INFO
    }

    # Default to bge_m3 if indexed, else first available
    default_idx = 0
    if cfg.EMBEDDING_PROVIDER in indexed:
        default_idx = list(provider_options.keys()).index(cfg.EMBEDDING_PROVIDER)

    selected_provider = st.selectbox(
        "Select embedding model:",
        options=list(provider_options.keys()),
        format_func=lambda p: provider_options[p],
        index=default_idx,
        key="provider_select",
    )

    info = PROVIDER_INFO.get(selected_provider, {})
    st.caption(info.get("desc", ""))

    if len(indexed) < len(EmbeddingProvider):
        not_indexed = [p.value for p in EmbeddingProvider if p.value not in indexed]
        with st.expander("Index more providers"):
            for p in not_indexed:
                st.code(f"python ingest.py --provider {p}", language="bash")

    st.divider()

    # ── LLM provider selector ─────────────────────────────────────────────────
    st.subheader("🤖 LLM Provider")

    llm_options = {
        p: f"{LLM_INFO[p]['color']}  {LLM_INFO[p]['label']}"
        for p in LLM_INFO
    }

    default_llm_idx = 0
    if cfg.LLM_PROVIDER in llm_options:
        default_llm_idx = list(llm_options.keys()).index(cfg.LLM_PROVIDER)

    selected_llm = st.selectbox(
        "Select answering model:",
        options=list(llm_options.keys()),
        format_func=lambda p: llm_options[p],
        index=default_llm_idx,
        key="llm_select",
    )
    llm_info = LLM_INFO.get(selected_llm, {})
    st.caption(llm_info.get("desc", ""))

    st.divider()

    # Sample questions
    st.subheader("📋 Sample Clinical Questions")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True, key=f"sample_{q[:25]}"):
            st.session_state.prefill_question = q

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state[history_key] = []
            st.rerun()
    with col2:
        if st.button("🔄 Reload Index", use_container_width=True):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()

    st.caption("LlamaParse · LlamaIndex · ChromaDB\nCohere Reranker · Gemini 2.5 Flash · DeepSeek-R1")


# ─── Main area ────────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([5, 1])
with col_title:
    st.title("ClinicalRAG — Physician Assistant")
    st.caption("Answers are grounded in your medical textbooks with inline citations.")
with col_badge:
    st.markdown(
        f'<div style="padding-top:18px">'
        f'<span class="provider-badge">{info.get("color","")} {selected_provider}</span><br>'
        f'<span class="provider-badge">{llm_info.get("color","")} {selected_llm}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

# Per-provider+llm message history (switching either resets context cleanly)
history_key = f"messages_{selected_provider}_{selected_llm}"
if history_key not in st.session_state:
    st.session_state[history_key] = []

# Render history
for msg in st.session_state[history_key]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📚 Sources & Passages", expanded=False):
                for s in msg["sources"]:
                    st.markdown(
                        f'<span class="source-badge">{s["label"]}</span> '
                        f'<span style="color:grey;font-size:0.72rem">score: {s["score"]}</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(s["text"][:500] + "…")
                    st.divider()

# Input
prefill    = st.session_state.pop("prefill_question", "")
user_input = st.chat_input("Ask a clinical question…") or (prefill or None)

if user_input:
    st.session_state[history_key].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner(f"Searching ({selected_provider}) · answering ({selected_llm}) …"):
            try:
                pipeline   = get_pipeline(selected_provider, selected_llm)
                rag_resp: RAGResponse = pipeline.query(user_input)

                st.markdown(rag_resp.answer)

                source_info = [
                    {
                        "label": n.node.metadata.get("display_source", "Unknown"),
                        "text":  n.node.get_content().strip(),
                        "score": round(n.score or 0, 3),
                    }
                    for n in rag_resp.source_nodes
                ]

                with st.expander("📚 Sources & Passages", expanded=False):
                    for s in source_info:
                        st.markdown(
                            f'<span class="source-badge">{s["label"]}</span> '
                            f'<span style="color:grey;font-size:0.72rem">score: {s["score"]}</span>',
                            unsafe_allow_html=True,
                        )
                        st.caption(s["text"][:500] + "…")
                        st.divider()

                st.session_state[history_key].append({
                    "role":    "assistant",
                    "content": rag_resp.answer,
                    "sources": source_info,
                })

            except RuntimeError as e:
                msg = (
                    f"⚠️ **Pipeline error:** {e}\n\n"
                    f"Make sure you've run:\n"
                    f"```\npython ingest.py --provider {selected_provider}\n```"
                )
                st.error(msg)
                st.session_state[history_key].append({"role": "assistant", "content": msg})
