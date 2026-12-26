"""Streamlit interface for the RAG-Based University Textbook Chatbot.

Run with:
    streamlit run app.py

The interface only renders state and collects input. All retrieval and answer
logic lives in the ``rag`` package, and all settings live in ``config``.
"""

from __future__ import annotations

import html
import logging
from typing import Any

import streamlit as st

from config.settings import PROJECT_ROOT, Settings, get_settings
from rag.embeddings import EmbeddingError
from rag.llm_handler import LLMError
from rag.pdf_processor import PDFProcessingError
from rag.rag_pipeline import (
    STATUS_ANSWERED,
    STATUS_LLM_NOT_CONFIGURED,
    STATUS_NOT_FOUND,
    STATUS_OUT_OF_SCOPE,
    PipelineNotReadyError,
    RAGPipeline,
)
from rag.retriever import RetrieverError
from rag.vector_store import VectorStoreError
from utils.helpers import (
    compute_file_hash,
    format_pages,
    load_css,
    markdown_to_safe_html,
    truncate_text,
)

logger = logging.getLogger(__name__)

CSS_PATH = PROJECT_ROOT / "assets" / "styles.css"
EXCERPT_PREVIEW_CHARS = 420

# Label and colour class of the status chip shown on each assistant answer.
STATUS_CHIPS: dict[str, tuple[str, str]] = {
    STATUS_ANSWERED: ("Answered from chapter", "chip-navy"),
    STATUS_NOT_FOUND: ("Not in chapter", "chip-burgundy"),
    STATUS_OUT_OF_SCOPE: ("Outside scope", "chip-burgundy"),
    STATUS_LLM_NOT_CONFIGURED: ("Setup needed", "chip-burgundy"),
    "error": ("Error", "chip-burgundy"),
}

st.set_page_config(
    page_title="University Textbook Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_pipeline() -> RAGPipeline:
    """Create one pipeline per server process (loads the embedding model once)."""
    return RAGPipeline(get_settings())


def init_state() -> None:
    """Create the session state keys used by the interface."""
    defaults: dict[str, Any] = {
        "messages": [],
        "doc_info": None,
        "processed_hash": None,
        "failed_hash": None,
        "last_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# --------------------------------------------------------------------------- HTML


def status_row(dot_class: str, label: str, value: str) -> str:
    """Return the HTML of one row in a document status card."""
    return (
        f'<div class="status-row"><span class="dot {dot_class}"></span>'
        f'<div class="status-text"><span class="status-label">{html.escape(label)}</span>'
        f'<span class="status-value">{html.escape(value)}</span></div></div>'
    )


def build_status_html(
    pipeline: RAGPipeline | None, doc_info: dict[str, Any] | None, last_error: str | None
) -> str:
    """Return the HTML card that shows the state of the document pipeline."""
    rows: list[str] = []
    if doc_info:
        rows.append(status_row("dot-done", "Document uploaded", str(doc_info["filename"])))
        extraction = (
            f"Complete - {doc_info['page_count']} pages, {doc_info['characters']:,} characters"
        )
        if doc_info["pages_without_text"]:
            rows.append(
                status_row(
                    "dot-warn",
                    "Text extraction",
                    "Complete with warnings - pages without selectable text: "
                    f"{format_pages(doc_info['pages_without_text'])}",
                )
            )
        else:
            rows.append(status_row("dot-done", "Text extraction", extraction))
        model_short = str(doc_info["embedding_model"]).split("/")[-1]
        rows.append(
            status_row(
                "dot-done",
                "Embeddings generated",
                f"{doc_info['chunk_count']} chunks embedded with {model_short}",
            )
        )
        rows.append(
            status_row(
                "dot-done",
                "Vector database",
                f"Ready - FAISS index with {doc_info['chunk_count']} vectors",
            )
        )
    else:
        rows.append(status_row("dot-pending", "Document uploaded", "No document uploaded"))
        rows.append(status_row("dot-pending", "Text extraction", "Waiting for a PDF chapter"))
        rows.append(status_row("dot-pending", "Embeddings generated", "Not started"))
        rows.append(status_row("dot-pending", "Vector database", "Not ready"))

    if last_error:
        rows.append(
            status_row("dot-warn", "Last processing result", truncate_text(last_error, 240))
        )
    return '<div class="status-card">' + "".join(rows) + "</div>"


def build_llm_html(pipeline: RAGPipeline | None) -> str:
    """Return the HTML card that shows the language model configuration."""
    if pipeline is None:
        return (
            '<div class="status-card">'
            + status_row("dot-pending", "Answer generation", "Unavailable")
            + "</div>"
        )
    if pipeline.llm.is_configured():
        rows = status_row("dot-done", "Answer generation", f"Ready - {pipeline.llm.display_name}")
        return '<div class="status-card">' + rows + "</div>"

    key_variable = pipeline.settings.llm_api_key_env or "API key"
    note = (
        f'<div class="side-note">Add {html.escape(key_variable)} to the .env file and restart '
        "the app to enable answers. Upload, retrieval, and references already work.</div>"
    )
    return (
        '<div class="status-card">'
        + status_row("dot-warn", "Answer generation", "Not configured")
        + "</div>"
        + note
    )


def build_doc_bar_html(doc_info: dict[str, Any]) -> str:
    """Return the HTML summary bar for the indexed chapter."""
    items = [
        ("Chapter", str(doc_info["filename"])),
        ("Pages", str(doc_info["page_count"])),
        ("Chunks indexed", str(doc_info["chunk_count"])),
        ("Embedding model", str(doc_info["embedding_model"]).split("/")[-1]),
        ("Vector store", "FAISS"),
    ]
    spans = "".join(
        '<div class="doc-bar-item">'
        f'<span class="doc-bar-label">{html.escape(label)}</span>'
        f'<span class="doc-bar-value">{html.escape(value)}</span>'
        "</div>"
        for label, value in items
    )
    return f'<div class="doc-bar">{spans}</div>'


def build_references_html(references: list[dict[str, Any]]) -> str:
    """Return the HTML of the references box shown under an assistant answer."""
    pages = format_pages(int(ref.get("page", 0)) for ref in references)
    parts: list[str] = []
    for ref in references:
        excerpt = truncate_text(
            str(ref.get("display_excerpt") or ref.get("excerpt", "")), EXCERPT_PREVIEW_CHARS
        )
        score = float(ref.get("score", 0.0))
        parts.append(
            '<div class="ref-item"><div class="ref-head">'
            f'<span class="ref-page">Page {int(ref.get("page", 0))}'
            f'<span class="ref-source">{html.escape(str(ref.get("source", "")))}</span></span>'
            f'<span class="ref-score">Similarity {score:.2f}</span></div>'
            f'<div class="ref-excerpt">{html.escape(excerpt)}</div></div>'
        )
    return (
        '<div class="references">'
        f'<div class="references-title">References - Pages {html.escape(pages)}</div>'
        + "".join(parts)
        + "</div>"
    )


def render_message(message: dict[str, Any]) -> None:
    """Render one chat message, and its references when it is an answer."""
    role = message.get("role")
    if role == "user":
        body = html.escape(str(message.get("content", "")))
        st.markdown(
            '<div class="chat-row user"><div class="bubble bubble-user">'
            '<div class="bubble-label">You</div>'
            f'<div class="bubble-body">{body}</div></div></div>',
            unsafe_allow_html=True,
        )
        return

    status = str(message.get("status", STATUS_ANSWERED))
    chip_label, chip_class = STATUS_CHIPS.get(status, ("Answer", "chip-navy"))
    body = markdown_to_safe_html(str(message.get("content", "")))
    model = message.get("model")
    meta = (
        f'<div class="bubble-meta">Model: {html.escape(str(model))}</div>' if model else ""
    )
    st.markdown(
        '<div class="chat-row assistant"><div class="bubble bubble-assistant">'
        '<div class="bubble-label">Assistant'
        f'<span class="chip {chip_class}">{html.escape(chip_label)}</span></div>'
        f'<div class="bubble-body">{body}</div>{meta}</div></div>',
        unsafe_allow_html=True,
    )
    references = message.get("references") or []
    if references:
        st.markdown(build_references_html(references), unsafe_allow_html=True)


def render_header(settings: Settings) -> None:
    """Render the navy application header with title and subtitle."""
    st.markdown(
        '<div class="app-header"><div class="app-overline">Academic Study Assistant</div>'
        f"<h1>{html.escape(settings.app_title)}</h1>"
        '<div class="app-accent"></div>'
        f"<p>{html.escape(settings.app_subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------- Actions


def process_upload(
    pipeline: RAGPipeline, filename: str, file_bytes: bytes, file_hash: str, slot: Any
) -> None:
    """Index a newly uploaded PDF and update the session state."""

    def on_stage(message: str) -> None:
        slot.info(message)

    try:
        result = pipeline.index_pdf(file_bytes, filename, doc_hash=file_hash, on_stage=on_stage)
    except (PDFProcessingError, EmbeddingError, VectorStoreError) as exc:
        st.session_state.failed_hash = file_hash
        st.session_state.last_error = str(exc)
        slot.empty()
        return
    except Exception as exc:  # unexpected error: report it instead of crashing
        logger.exception("Unexpected error while indexing %s", filename)
        st.session_state.failed_hash = file_hash
        st.session_state.last_error = f"Unexpected error while processing the PDF: {exc}"
        slot.empty()
        return

    document = result.document
    st.session_state.doc_info = {
        "filename": document.filename,
        "page_count": document.page_count,
        "usable_pages": document.usable_pages,
        "characters": document.extracted_characters,
        "pages_without_text": list(document.pages_without_text),
        "chunk_count": result.chunk_count,
        "embedding_model": result.embedding_model,
    }
    st.session_state.processed_hash = file_hash
    st.session_state.failed_hash = None
    st.session_state.last_error = None
    slot.empty()

    message = (
        f"Indexed '{document.filename}': {document.page_count} pages, "
        f"{result.chunk_count} chunks. You can ask questions now."
    )
    if document.pages_without_text:
        message += (
            " Note: pages without selectable text: "
            f"{format_pages(document.pages_without_text)}."
        )
    slot.success(message)


def handle_question(pipeline: RAGPipeline, question: str) -> None:
    """Answer a student question and append both messages to the history."""
    question = question.strip()
    if not question:
        return

    history = [dict(message) for message in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})

    try:
        with st.spinner("Searching the chapter and composing an answer..."):
            result = pipeline.answer_question(question, history=history)
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": result.answer,
            "status": result.status,
            "model": result.model,
            "references": [reference.to_dict() for reference in result.references],
        }
    except (LLMError, PipelineNotReadyError, RetrieverError) as exc:
        assistant_message = {
            "role": "assistant",
            "content": str(exc),
            "status": "error",
            "model": None,
            "references": [],
        }
    except Exception:
        logger.exception("Unexpected error while answering a question")
        assistant_message = {
            "role": "assistant",
            "content": "An unexpected error occurred while answering the question. Please try again.",
            "status": "error",
            "model": None,
            "references": [],
        }

    st.session_state.messages.append(assistant_message)
    st.rerun()


# -------------------------------------------------------------------------- Views


def render_sidebar(pipeline: RAGPipeline | None) -> None:
    """Render upload controls, document status, and LLM status in the sidebar."""
    with st.sidebar:
        st.markdown('<div class="side-title">Document Workspace</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="side-caption">Upload one textbook chapter in PDF format. The chapter '
            "is extracted, split into chunks, embedded, and indexed for retrieval.</div>",
            unsafe_allow_html=True,
        )

        if pipeline is None:
            st.warning("Document processing is unavailable because the embedding model failed to load.")
        else:
            uploaded = st.file_uploader(
                "Textbook chapter (PDF)",
                type=["pdf"],
                key="pdf_uploader",
                label_visibility="collapsed",
            )
            slot = st.empty()
            if uploaded is not None:
                file_bytes = uploaded.getvalue()
                file_hash = compute_file_hash(file_bytes)
                if file_hash == st.session_state.processed_hash and pipeline.is_ready:
                    # Same chapter as the current index: keep the index and the chat.
                    st.session_state.failed_hash = None
                    st.session_state.last_error = None
                elif file_hash not in {
                    st.session_state.failed_hash,
                    st.session_state.processed_hash,
                }:
                    process_upload(pipeline, uploaded.name, file_bytes, file_hash, slot)

        st.markdown('<div class="side-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="side-title">Document Status</div>', unsafe_allow_html=True)
        st.markdown(
            build_status_html(pipeline, st.session_state.doc_info, st.session_state.last_error),
            unsafe_allow_html=True,
        )

        st.markdown('<div class="side-divider"></div>', unsafe_allow_html=True)
        st.markdown('<div class="side-title">Language Model</div>', unsafe_allow_html=True)
        st.markdown(build_llm_html(pipeline), unsafe_allow_html=True)


def render_main(pipeline: RAGPipeline, settings: Settings) -> None:
    """Render the chapter summary, conversation, references, and question box."""
    ready = pipeline.is_ready and st.session_state.doc_info is not None
    doc_info = st.session_state.doc_info

    if doc_info:
        st.markdown(build_doc_bar_html(doc_info), unsafe_allow_html=True)

    heading_col, button_col = st.columns([4, 1.4], vertical_alignment="center")
    with heading_col:
        st.markdown('<div class="section-title">Conversation</div>', unsafe_allow_html=True)
    with button_col:
        if st.button(
            "Clear conversation",
            type="secondary",
            use_container_width=True,
            disabled=not st.session_state.messages,
            key="clear_conversation",
        ):
            st.session_state.messages = []
            st.rerun()

    messages = st.session_state.messages
    if not messages:
        if ready:
            st.markdown(
                '<div class="empty-state"><h3>Your chapter is indexed</h3>'
                "<p>Ask a question about the chapter in the box below. Every answer includes "
                "page references and the textbook excerpts that support it.</p>"
                '<p class="hint">Example questions: What is the definition of deep learning? '
                "How do precision and recall differ? What is the bias-variance trade-off?</p></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="empty-state"><h3>Start with a textbook chapter</h3>'
                "<p>Upload a PDF chapter in the Document Workspace. The assistant extracts the "
                "text, builds a searchable index, and then answers questions with page "
                "references.</p>"
                '<p class="hint">The assistant answers only from the uploaded chapter. It does '
                "not use general knowledge.</p></div>",
                unsafe_allow_html=True,
            )
    else:
        for message in messages:
            render_message(message)

    placeholder = (
        "Ask a question about the uploaded chapter"
        if ready
        else "Upload and process a PDF chapter to enable questions"
    )
    question = st.chat_input(
        placeholder=placeholder,
        disabled=not ready,
        max_chars=settings.max_question_chars,
        key="question_input",
    )
    if question:
        handle_question(pipeline, question)


def main() -> None:
    """Application entry point."""
    init_state()
    settings = get_settings()
    st.markdown(f"<style>{load_css(CSS_PATH)}</style>", unsafe_allow_html=True)

    pipeline: RAGPipeline | None = None
    pipeline_error: str | None = None
    try:
        pipeline = load_pipeline()
    except Exception as exc:  # embedding model or configuration failure at startup
        logger.exception("The RAG pipeline could not be initialised")
        pipeline_error = str(exc)

    render_header(settings)
    render_sidebar(pipeline)

    if pipeline is None:
        st.error(
            "The assistant could not start because the embedding model or the configuration "
            f"is not available. {pipeline_error}"
        )
        return
    render_main(pipeline, settings)


if __name__ == "__main__":
    main()
