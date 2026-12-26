"""End-to-end RAG pipeline: index a PDF chapter, retrieve context, answer questions.

Flow for a question:
    1. The retriever embeds the question and searches the FAISS index.
    2. The relevance gate rejects questions that are unrelated to the chapter.
    3. The retrieved chunks become the numbered context for the LLM prompt.
    4. The LLM answer is checked for the standard "not found" refusal.
    5. The answer, status, and references (page numbers and excerpts) are returned.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from config.settings import Settings
from rag.embeddings import EmbeddingModel
from rag.llm_handler import LLMHandler
from rag.pdf_processor import ExtractedDocument, PDFProcessingError, extract_pdf
from rag.retriever import Retriever, RetrieverError
from rag.text_chunker import chunk_document
from rag.vector_store import FAISSVectorStore
from utils.helpers import sanitize_answer, truncate_text

# Answer statuses returned by RAGPipeline.answer_question
STATUS_ANSWERED = "answered"            # grounded answer generated from the chapter
STATUS_NOT_FOUND = "not_found"          # in scope, but the chapter has no answer
STATUS_OUT_OF_SCOPE = "out_of_scope"    # rejected by the relevance gate
STATUS_LLM_NOT_CONFIGURED = "llm_not_configured"  # retrieval worked, LLM needs setup

# Fixed message used when the relevance gate rejects a question.
OUT_OF_SCOPE_MESSAGE = (
    "This question is outside the scope of the uploaded textbook chapter. "
    "I can only answer questions related to the uploaded textbook. "
    "Please ask about a topic, definition, or concept that the chapter covers."
)

# Exact sentence the model must return when the chapter does not contain the answer.
NOT_FOUND_MESSAGE = "The information could not be found in the uploaded chapter."

SYSTEM_PROMPT = f"""You are the University Textbook Assistant, an academic study assistant for university students.

You answer questions about ONE uploaded textbook chapter. You must use ONLY the context passages given in each request.

Rules:
1. Use only the information in the CONTEXT section. Each passage starts with the page number it came from.
2. Do not use outside knowledge to answer. Do not invent facts, examples, numbers, or citations.
3. If the context contains the information needed to answer the question, answer it in your own words, even when the wording of the question differs from the wording of the chapter. Refuse only when the required information is truly absent.
4. If the context does not contain enough information to answer the question, reply with exactly this sentence and nothing else: "{NOT_FOUND_MESSAGE}"
5. If the question is unrelated to the chapter (for example, sport, weather, politics, entertainment, or general knowledge), reply that the question is outside the scope of the uploaded chapter. Do not answer it.
6. Explain difficult ideas in simple, student-friendly language. Keep the original meaning of academic definitions and technical terms.
7. Support your statements with page references in the form (Page 4). The page number must be the page of the passage that contains the fact you state; do not cite a page for a fact that is not on that page.
8. If the answer needs information from several passages, combine them into one coherent answer.
9. Keep the answer focused on the question. Use short paragraphs or simple bullet points when helpful. Do not use nested sub-bullets, Markdown tables, or horizontal rules.
10. Refer to "the uploaded chapter", never "the context" or "the passages".
11. Write formulas in plain text, for example: precision = TP / (TP + FP). Do not use LaTeX, display math delimiters, or code blocks.
12. Do not use emojis, icons, or decorative symbols."""

# Phrases that identify a refusal or out-of-scope answer from the model.
_REFUSAL_MARKERS = (
    "could not be found",
    "couldn't be found",
    "cannot be found",
    "can't be found",
    "not found in the uploaded",
    "not mentioned in the uploaded",
    "not covered in the uploaded",
    "is not in the uploaded",
    "outside the scope",
    "only answer questions about",
)


class PipelineNotReadyError(Exception):
    """Raised when a question is asked before a document is indexed."""


@dataclass(frozen=True)
class DocumentReference:
    """A retrieved passage shown as supporting evidence for an answer.

    ``excerpt`` is the full text sent to the LLM (a primary chunk plus any
    merged same-page neighbour text). ``display_excerpt`` is the primary chunk
    shown in the References box.
    """

    page: int
    source: str
    excerpt: str
    score: float
    display_excerpt: str = ""

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation for the UI session state."""
        return {
            "page": self.page,
            "source": self.source,
            "excerpt": self.excerpt,
            "display_excerpt": self.display_excerpt or self.excerpt,
            "score": self.score,
        }


@dataclass(frozen=True)
class IndexResult:
    """Summary of a document indexing operation."""

    document: ExtractedDocument
    chunk_count: int
    embedding_model: str
    reused_existing_index: bool = False


@dataclass(frozen=True)
class AnswerResult:
    """Answer to one student question, with status and supporting references."""

    question: str
    answer: str
    status: str
    references: list[DocumentReference] = field(default_factory=list)
    top_score: float = 0.0
    model: str | None = None


def build_context(references: Sequence[DocumentReference]) -> str:
    """Format retrieved passages with their page numbers for the LLM prompt."""
    return "\n\n".join(
        f"[Page {reference.page} | {reference.source}]\n{reference.excerpt.strip()}"
        for reference in references
    )


def build_history_block(
    history: Sequence[dict[str, object]],
    max_turns: int,
    max_answer_chars: int,
) -> str:
    """Format earlier conversation turns so the model understands follow-ups."""
    usable = [
        message
        for message in history
        if message.get("role") in {"user", "assistant"}
        and message.get("status") in {None, STATUS_ANSWERED, STATUS_NOT_FOUND}
    ]
    if max_turns <= 0 or not usable:
        return ""

    recent = usable[-(max_turns * 2):]
    lines: list[str] = []
    for message in recent:
        content = truncate_text(str(message.get("content", "")), max_answer_chars)
        speaker = "Student" if message.get("role") == "user" else "Assistant"
        lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def build_user_prompt(
    question: str,
    references: Sequence[DocumentReference],
    history_block: str = "",
) -> str:
    """Build the user prompt that contains context, history, and the question."""
    parts = ["CONTEXT FROM THE UPLOADED CHAPTER:", build_context(references)]
    if history_block:
        parts.extend(
            [
                "",
                "EARLIER CONVERSATION (use only to understand follow-up questions):",
                history_block,
            ]
        )
    parts.extend(["", f"STUDENT QUESTION:\n{question}", "", "ANSWER:"])
    return "\n".join(parts)


def is_refusal(answer: str) -> bool:
    """True when the model answer is a 'not found' or 'out of scope' refusal."""
    lowered = answer.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


class RAGPipeline:
    """Coordinates PDF indexing, retrieval, and grounded answer generation."""

    def __init__(self, settings: Settings, embedding_model: EmbeddingModel | None = None) -> None:
        self.settings = settings
        self.embedding_model = embedding_model or EmbeddingModel(
            settings.embedding_model_name, settings.embedding_device
        )
        self.llm = LLMHandler(settings)
        self.vector_store = FAISSVectorStore()
        self.retriever: Retriever | None = None
        self.document: ExtractedDocument | None = None
        self.doc_hash: str | None = None
        self.chunk_count: int = 0

    @property
    def is_ready(self) -> bool:
        """True when a chapter is indexed and questions can be answered."""
        return self.vector_store.is_ready and self.retriever is not None

    def index_pdf(
        self,
        file_bytes: bytes,
        filename: str,
        doc_hash: str | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> IndexResult:
        """Extract, chunk, embed, and index one PDF chapter.

        If ``doc_hash`` matches the document already indexed, nothing is
        recomputed and ``reused_existing_index`` is True.

        Args:
            file_bytes: Raw bytes of the uploaded PDF.
            filename: Original file name, stored as source metadata.
            doc_hash: Optional hash of the file bytes for reuse detection.
            on_stage: Optional callback that receives progress messages.

        Returns:
            An :class:`IndexResult` describing the indexed document.

        Raises:
            PDFProcessingError: The PDF is empty, damaged, or needs OCR.
            EmbeddingError: Embedding generation failed.
            VectorStoreError: The FAISS index could not be built.
        """
        if doc_hash and doc_hash == self.doc_hash and self.is_ready and self.document:
            return IndexResult(
                document=self.document,
                chunk_count=self.chunk_count,
                embedding_model=self.embedding_model.model_name,
                reused_existing_index=True,
            )

        def report(message: str) -> None:
            if on_stage is not None:
                on_stage(message)

        report("Extracting text from the PDF pages...")
        extracted = extract_pdf(file_bytes, filename)

        report("Splitting the text into overlapping chunks...")
        chunks = chunk_document(extracted, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise PDFProcessingError(
                f"'{filename}' was read, but no usable text chunks could be created from it."
            )

        report(f"Generating embeddings for {len(chunks)} chunks...")
        vectors = self.embedding_model.embed_documents([chunk.page_content for chunk in chunks])

        report("Building the FAISS vector index...")
        store = FAISSVectorStore()
        store.build(chunks, vectors)

        # Replace the pipeline state only after every step succeeded.
        self.vector_store = store
        self.retriever = Retriever(
            vector_store=store,
            embedding_model=self.embedding_model,
            top_k=self.settings.top_k,
            min_relevance_score=self.settings.min_relevance_score,
            expand_neighbors=self.settings.expand_neighbors,
            neighbor_min_score=self.settings.neighbor_min_score,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.document = extracted
        self.doc_hash = doc_hash
        self.chunk_count = len(chunks)

        return IndexResult(
            document=extracted,
            chunk_count=len(chunks),
            embedding_model=self.embedding_model.model_name,
            reused_existing_index=False,
        )

    def _to_references(self, matches: Sequence[object]) -> list[DocumentReference]:
        return [
            DocumentReference(
                page=int(match.document.metadata.get("page", 0)),  # type: ignore[attr-defined]
                source=str(match.document.metadata.get("source", "Uploaded PDF")),  # type: ignore[attr-defined]
                excerpt=match.document.page_content,  # type: ignore[attr-defined]
                score=round(float(match.score), 4),  # type: ignore[attr-defined]
                display_excerpt=str(
                    match.document.metadata.get("primary_text")  # type: ignore[attr-defined]
                    or match.document.page_content  # type: ignore[attr-defined]
                ),
            )
            for match in matches
        ]

    def answer_question(
        self,
        question: str,
        history: Sequence[dict[str, object]] | None = None,
    ) -> AnswerResult:
        """Answer one student question using the indexed chapter.

        Args:
            question: The student question.
            history: Earlier chat messages (dicts with ``role``, ``content``,
                and optional ``status``). Used only to resolve follow-ups.

        Returns:
            An :class:`AnswerResult` with the answer text, a status, and the
            references (page numbers and excerpts) used for the answer.

        Raises:
            PipelineNotReadyError: No document is indexed yet.
            RetrieverError: The question is empty.
        """
        if not self.is_ready or self.retriever is None:
            raise PipelineNotReadyError(
                "No chapter is indexed yet. Upload and process a PDF chapter first."
            )

        question = " ".join((question or "").split())[: self.settings.max_question_chars]
        if not question:
            raise RetrieverError("The question is empty.")

        retrieval = self.retriever.retrieve(question)

        # Layer 1 guard: embedding-similarity gate, independent of the LLM.
        if not retrieval.is_in_scope:
            return AnswerResult(
                question=question,
                answer=OUT_OF_SCOPE_MESSAGE,
                status=STATUS_OUT_OF_SCOPE,
                references=[],
                top_score=round(retrieval.top_score, 4),
            )

        references = self._to_references(retrieval.matches)

        if not self.llm.is_configured():
            return AnswerResult(
                question=question,
                answer=self.llm.setup_message(),
                status=STATUS_LLM_NOT_CONFIGURED,
                references=references,
                top_score=round(retrieval.top_score, 4),
            )

        history_block = build_history_block(
            history or [],
            max_turns=self.settings.llm_history_turns,
            max_answer_chars=self.settings.max_history_answer_chars,
        )
        user_prompt = build_user_prompt(question, references, history_block)
        raw_answer = self.llm.generate(SYSTEM_PROMPT, user_prompt)
        answer = sanitize_answer(raw_answer)

        # Layer 2 guard: the prompt forces a refusal when the context lacks the answer.
        status = STATUS_NOT_FOUND if is_refusal(answer) else STATUS_ANSWERED
        if status == STATUS_NOT_FOUND and answer != NOT_FOUND_MESSAGE and is_refusal(answer):
            # Keep a short model refusal, or replace long/unsupported text.
            if len(answer) > 400:
                answer = NOT_FOUND_MESSAGE

        return AnswerResult(
            question=question,
            answer=answer,
            status=status,
            references=references,
            top_score=round(retrieval.top_score, 4),
            model=self.llm.display_name,
        )
