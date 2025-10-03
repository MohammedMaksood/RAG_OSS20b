"""
Streamlit UI for testing Islamic RAG system.
Provides chat interface with source display and statistics.
"""

import time
from datetime import datetime
from uuid import uuid4

import streamlit as st
from loguru import logger

from src.rag.chain import ask_question, clear_session_history, stream_answer
from src.ingestion.vectorize import get_vector_store
from src.utils.config import get_settings

# Page configuration
st.set_page_config(
    page_title="Islamic RAG System",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "query_count" not in st.session_state:
    st.session_state.query_count = 0

if "total_response_time" not in st.session_state:
    st.session_state.total_response_time = 0

if "rag_enabled" not in st.session_state:
    st.session_state.rag_enabled = True

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")

    # Session info
    st.subheader("Session")
    st.text(f"ID: {st.session_state.session_id[:8]}...")

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        clear_session_history(st.session_state.session_id)
        st.session_state.messages = []
        st.session_state.query_count = 0
        st.session_state.total_response_time = 0
        st.success("Conversation cleared!")
        st.rerun()

    if st.button("🔄 New Session", use_container_width=True):
        st.session_state.session_id = str(uuid4())
        st.session_state.messages = []
        st.session_state.query_count = 0
        st.session_state.total_response_time = 0
        st.success("New session started!")
        st.rerun()

    st.divider()

    # RAG Control
    st.subheader("🤖 RAG Control")
    rag_enabled = st.toggle("Enable RAG System", value=st.session_state.rag_enabled, key="rag_toggle")
    st.session_state.rag_enabled = rag_enabled

    if not rag_enabled:
        st.warning("⚠️ RAG System is currently disabled")
    else:
        st.success("✅ RAG System is active")

    st.divider()

    # Source filters
    st.subheader("Source Filters")
    source_filter = st.selectbox(
        "Source Type",
        options=["All Sources", "Quran Only", "Hadith Only", "Scholarly Works"],
        index=0,
    )

    hadith_collection = None
    if source_filter == "Hadith Only":
        hadith_collection = st.selectbox(
            "Hadith Collection",
            options=["All Collections", "Bukhari", "Muslim", "Abu Dawud", "Tirmidhi"],
            index=0,
        )

    st.divider()

    # Model parameters
    st.subheader("Model Parameters")
    top_k = st.slider("Retrieved Sources (Top K)", min_value=1, max_value=10, value=5)
    enable_reranking = st.checkbox("Enable Re-ranking", value=True)
    streaming = st.checkbox("Enable Streaming", value=False)

    st.divider()

    # Statistics
    st.subheader("📊 Statistics")
    st.metric("Queries", st.session_state.query_count)

    if st.session_state.query_count > 0:
        avg_time = st.session_state.total_response_time / st.session_state.query_count
        st.metric("Avg Response Time", f"{avg_time:.2f}s")

    # Collection info
    st.divider()
    st.subheader("🗄️ Database Info")
    try:
        vector_store = get_vector_store()
        collection_info = vector_store.get_collection_info()
        if collection_info:
            st.metric("Total Documents", collection_info.get("points_count", 0))
            st.caption(f"Collection: {collection_info.get('name', 'Unknown')}")
    except Exception as e:
        st.error(f"Database connection error")

# Main chat interface
st.title("📖 Islamic RAG Assistant")
st.markdown(
    """
    Ask questions about Islam based on **Quran**, **Hadith**, and **Islamic scholarly works**.
    All responses are grounded in authentic sources with proper citations.
    """
)

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Display sources if available
        if message["role"] == "assistant" and "sources" in message:
            with st.expander("📚 View Sources"):
                for i, source in enumerate(message["sources"], 1):
                    metadata = source["metadata"]
                    st.markdown(f"**Source {i}** (Score: {metadata.get('score', 0):.2f})")
                    st.caption(
                        f"Type: {metadata.get('source_type', 'Unknown')} | "
                        f"Book: {metadata.get('book_name', 'Unknown')} | "
                        f"Page: {metadata.get('page_number', 'N/A')}"
                    )
                    st.text(source["content"][:300] + "...")
                    st.divider()

# Chat input
if prompt := st.chat_input("Ask a question about Islam..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # Prepare filters
    filters = None
    if source_filter == "Quran Only":
        filters = {"source_type": "quran"}
    elif source_filter == "Hadith Only":
        filters = {"source_type": "hadith"}
        if hadith_collection and hadith_collection != "All Collections":
            filters["collection_name"] = hadith_collection.lower()
    elif source_filter == "Scholarly Works":
        filters = {"source_type": "scholarly"}

    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        sources_placeholder = st.empty()

        start_time = time.time()

        try:
            # Check if RAG is enabled
            if not st.session_state.rag_enabled:
                message_placeholder.info("🔌 RAG system is disabled. Enable it in the sidebar to get AI-generated answers.")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "RAG system is currently disabled. Please enable it in the sidebar to get responses."
                })
                st.stop()

            if streaming:
                # Streaming response
                full_response = ""
                for chunk in stream_answer(
                    question=prompt,
                    session_id=st.session_state.session_id,
                    filters=filters,
                ):
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")

                message_placeholder.markdown(full_response)

                # Get sources (make another call without streaming)
                result = ask_question(
                    question=prompt,
                    session_id=st.session_state.session_id,
                    filters=filters,
                )
                sources = result.get("sources", [])

            else:
                # Non-streaming response
                result = ask_question(
                    question=prompt,
                    session_id=st.session_state.session_id,
                    filters=filters,
                )

                answer = result.get("answer", "")
                sources = result.get("sources", [])

                message_placeholder.markdown(answer)
                full_response = answer

            # Calculate response time
            response_time = time.time() - start_time

            # Display sources
            if sources:
                with sources_placeholder.expander("📚 View Sources", expanded=False):
                    for i, source in enumerate(sources, 1):
                        metadata = source["metadata"]
                        st.markdown(f"**Source {i}** (Score: {metadata.get('score', 0):.2f})")
                        st.caption(
                            f"Type: {metadata.get('source_type', 'Unknown')} | "
                            f"Book: {metadata.get('book_name', 'Unknown')} | "
                            f"Page: {metadata.get('page_number', 'N/A')}"
                        )
                        st.text(source["content"][:300] + "...")
                        st.divider()

            # Update statistics
            st.session_state.query_count += 1
            st.session_state.total_response_time += response_time

            # Add assistant message
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources,
                    "response_time": response_time,
                }
            )

            # Show success message
            st.caption(f"✓ Response generated in {response_time:.2f}s")

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            error_msg = f"I apologize, but I encountered an error: {str(e)}"
            message_placeholder.error(error_msg)

            st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Footer
st.divider()
st.caption(
    "🤖 Powered by Ollama (gpt-oss:20b) | 🗄️ Qdrant Cloud | 🔗 LangChain/LangGraph"
)
st.caption(f"Session: {st.session_state.session_id[:8]}... | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
