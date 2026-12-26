# Project Report: RAG-Based University Textbook Chatbot

**University Textbook Assistant - AI-Powered Learning Through Your Course Materials**

---

## 1. Introduction and Project Objective

University students often study from long textbook chapters and need quick, reliable
answers about definitions, concepts, and formulas. General-purpose chatbots answer such
questions from their own training data. Their answers can be wrong, can come from another
book, and rarely show where the information came from.

This project builds a study assistant that answers questions **only from one uploaded
textbook chapter**. It uses Retrieval-Augmented Generation (RAG): the system finds the
passages of the chapter that are relevant to the question, gives those passages to a Large
Language Model (LLM), and asks the LLM to write an answer that is based only on them.

The objectives of the project are:

1. Accept a textbook chapter in PDF format, extract its text, and keep the page number of
   every passage.
2. Split the text into overlapping chunks, embed the chunks, and store them in a vector
   database.
3. For each student question, retrieve the most relevant chunks and generate a grounded
   answer with page references.
4. Refuse questions that are unrelated to the chapter or that the chapter does not answer,
   without inventing facts.
5. Provide a clean, professional Streamlit interface in a fixed navy blue, beige, and
   burgundy palette.
6. Provide an evaluation module that measures retrieval and answer quality on real test
   questions and reports actual results.

The sample chapter used for testing is `data/sample_chapter.pdf`, a 10-page chapter titled
*Chapter 3: Introduction to Machine Learning*, written for this project. It contains
sections on supervised, unsupervised, and reinforcement learning, neural networks and deep
learning, gradient descent, overfitting, evaluation metrics, ethical issues, review
questions, and a key-terms glossary.

---

## 2. RAG Architecture

The system is divided into layers so that the interface, the pipeline, and the
configuration stay separate:

| Layer | Files | Responsibility |
| --- | --- | --- |
| Interface | `app.py`, `assets/styles.css`, `.streamlit/config.toml` | Upload, status, chat, references, styling |
| Configuration | `config/settings.py`, `.env.example` | All settings and credentials from the environment |
| RAG pipeline | `rag/*.py` | PDF extraction, chunking, embeddings, vector store, retrieval, LLM, orchestration |
| Evaluation | `evaluation/evaluate.py`, `evaluation/test_questions.json` | Automated metrics and the results CSV |
| Utilities | `utils/helpers.py` | Hashing, safe HTML rendering, text helpers |

The pipeline is shown below.

```mermaid
flowchart TD
    A[PDF chapter upload] --> B[PyMuPDF text extraction per page]
    B --> C[Chunking: 1000 characters, 200 overlap, page metadata]
    C --> D[Sentence Transformers embeddings, 384 dimensions]
    D --> E[(FAISS index, cosine similarity)]
    Q[Student question] --> F[Question embedding]
    F --> G[Top-4 similarity search]
    E --> G
    G --> H{Relevance gate: top score >= 0.30}
    H -- No --> I[Out-of-scope message, no LLM call]
    H -- Yes --> J[Neighbour expansion on the same page]
    J --> K[Prompt: context passages with page labels, recent history, question]
    K --> L[LLM with strict grounded system prompt]
    L --> M{Refusal detected?}
    M -- Yes --> N[Not found in chapter message]
    M -- No --> O[Grounded answer with page citations]
    N --> P[References: page numbers, source, excerpts]
    O --> P
```

Design decisions:

- **Groq as the default LLM provider.** Groq offers a free tier with an OpenAI-compatible
  API, so the project is usable without a paid account. The default model is
  `openai/gpt-oss-20b`. The provider is configurable (`groq`, `openai`, `openrouter`,
  `ollama`), and the rest of the code does not depend on the provider.
- **Local embeddings.** `sentence-transformers/all-MiniLM-L6-v2` runs on the CPU, is small
  (about 90 MB), and needs no API key.
- **FAISS in memory.** The index is rebuilt when a chapter is uploaded and lives in the
  Streamlit server process for the session.
- **Two independent guards** for question scope: a similarity gate that does not use the
  LLM, and a strict system prompt that forces a refusal when the context lacks the answer.

---

## 3. PDF Text Extraction

`rag/pdf_processor.py` uses PyMuPDF to open the uploaded bytes and read the text layer of
each page. Every page becomes a `PDFPage(number, text)` object with a 1-based page number.
The extracted text is cleaned (null characters and repeated line breaks are removed) and
the function returns an `ExtractedDocument` with the file name, page count, total
character count, and the list of pages without usable text.

Error handling:

| Input | Result |
| --- | --- |
| Empty file | `PDFProcessingError`: the file is empty |
| Wrong extension or damaged file | `PDFProcessingError`: the file cannot be opened as a PDF |
| Password-protected file | `PDFProcessingError`: remove the password first |
| Scanned / image-only PDF | `ScannedPDFError`: explains that OCR is required |
| Partly scanned PDF | Text pages are indexed; the pages without text are listed as a warning |

A page with fewer than 25 characters is treated as having no usable text. If every page
(or more than half of the pages) has no usable text, the file is rejected with an OCR
message instead of producing an empty index.

Test result on the sample chapter: 10 pages, 26,644 characters, no pages without text.

---

## 4. Text Chunking Strategy

`rag/text_chunker.py` uses LangChain's `RecursiveCharacterTextSplitter` with:

- chunk size 1000 characters,
- chunk overlap 200 characters,
- separators `\n\n`, `\n`, `. `, `? `, `! `, `; `, `, `, space, and the empty string.

Each page is split separately. A chunk therefore never crosses a page boundary, and every
chunk stores `source` (file name), `page` (exact page number), and `chunk_index`.
Both parameters can be changed with `CHUNK_SIZE` and `CHUNK_OVERLAP`.

The overlap keeps context that crosses a boundary, for example a sentence that starts at
the end of one chunk and continues in the next. The sample chapter produced 34 chunks
(minimum 327, maximum 998, mean about 790 characters) with 3 to 4 chunks per page.

A weakness of fixed-size chunking is that one paragraph can be divided between two
neighbouring chunks. The evaluation showed this directly (Section 10, Q08 and Q09). The
retriever therefore adds **neighbour expansion**: after the top-k search, each retrieved
chunk is merged with the chunk before or after it when the neighbour is on the same page
and its similarity score also reaches `NEIGHBOR_MIN_SCORE` (default 0.30). Overlapping
text between the two chunks is removed once. The primary chunk is still the one shown in
the References box; the LLM receives the continuous text.

---

## 5. Embedding Generation

`rag/embeddings.py` wraps LangChain's `HuggingFaceEmbeddings` around
`sentence-transformers/all-MiniLM-L6-v2`.

- Output dimension: 384.
- Vectors are L2-normalised during encoding, so the inner product of two vectors equals
  their cosine similarity.
- Batch size: 32.
- Device: CPU by default (`EMBEDDING_DEVICE=cuda` is possible).
- An in-memory cache keyed by a SHA-1 digest of the text prevents the same text from
  being embedded twice.
- The model is loaded once per server process (`st.cache_resource` in `app.py`).

Measured on the test machine: embedding 34 chunks took about 1.1 seconds on CPU; the first
model load took about 20 seconds because the Hugging Face Hub was checked over a slow
connection (later loads use the local cache).

At the session level, re-uploading the same file is detected with a SHA-256 hash of its
bytes. The existing index is reused, no new embeddings are generated, and the chat is not
cleared.

---

## 6. Vector Database and Similarity Search

`rag/vector_store.py` implements `FAISSVectorStore` with `faiss.IndexFlatIP`, an exact
inner-product index over normalised vectors. Each stored vector keeps its LangChain
`Document`, so search results include the text, page number, file name, and chunk index.

`rag/retriever.py` implements `Retriever`:

1. Embed the question.
2. Rank every chunk by cosine similarity.
3. Keep the top-k chunks (k = 4 by default, `TOP_K`).
4. Apply the **relevance gate**: the best score must be at least
   `MIN_RELEVANCE_SCORE` (0.30). A question below the threshold is out of scope and
   receives a fixed message without an LLM call.
5. Apply neighbour expansion (Section 4).

The threshold was chosen from measurements, not by guessing. Test questions and 13 extra
probe questions gave these top scores:

| Question group | Top similarity range |
| --- | --- |
| Unrelated questions (16 probes: sport, weather, jokes, cooking, politics, etc.) | 0.047 - 0.177 |
| On-topic questions not covered by the chapter | 0.236 - 0.540 |
| Answerable questions (10) | 0.468 - 0.767 |

A threshold of 0.30 keeps a margin of about 0.12 above the highest unrelated probe and
0.17 below the lowest answerable question. Questions in the middle group (for example
"Apriori algorithm", 0.236) can be refused by the gate; the others (transfer learning,
0.540; transformers, 0.351) pass the gate and are refused by the LLM.

Example search: the question "What is deep learning?" returned the deep-learning chunk
from Page 5 with score 0.700 as the top result.

---

## 7. LLM Integration

`rag/llm_handler.py` provides `LLMHandler`, a provider-independent wrapper:

| Provider | Client | Credential | Default model |
| --- | --- | --- | --- |
| `groq` (default) | `ChatOpenAI` with the Groq endpoint | `GROQ_API_KEY` | `openai/gpt-oss-20b` |
| `openai` | `ChatOpenAI` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `openrouter` | `ChatOpenAI` with the OpenRouter endpoint | `OPENROUTER_API_KEY` | `openai/gpt-4o-mini` |
| `ollama` | `ChatOllama` | none (local server) | `llama3.2` |

Key properties:

- **No hardcoded credentials.** Keys are read from `.env` through python-dotenv.
- **Missing key is not a crash.** `LLMNotConfiguredError` carries step-by-step setup
  instructions; the pipeline returns them with status `llm_not_configured`, and the UI
  shows them in the answer bubble and in the sidebar.
- **Rate limits.** A free-tier limit (HTTP 429) is retried up to
  `LLM_RATE_LIMIT_RETRIES` times (default 3) after the wait time that the provider
  suggests.
- **Reasoning effort.** For Groq `gpt-oss` models, `LLM_REASONING_EFFORT=low` keeps
  answers fast and reduces token use. The parameter is not sent to other models.
- **Safe errors.** Error text is truncated and API keys are masked before it is shown.

`rag/rag_pipeline.py` builds the prompt. The system prompt requires the model to:

1. Use only the context passages (each labelled with its page).
2. Not invent facts, examples, or citations.
3. Answer in its own words when the context contains the information, even if the wording
   differs from the chapter.
4. Reply exactly "The information could not be found in the uploaded chapter." when the
   context lacks the answer.
5. Refuse unrelated questions.
6. Explain ideas simply while keeping academic definitions exact.
7. Cite the page that contains each stated fact in the form `(Page 4)`.
8. Combine several passages when needed.
9. Use short paragraphs and simple bullets, without nested bullets, Markdown tables, or
   horizontal rules.
10. Use plain-text formulas (no LaTeX) and no emojis or decorative symbols.

The user prompt contains the retrieved passages (`[Page 6 | sample_chapter.pdf] ...`), the
last two conversation turns (to understand follow-up questions), and the question. The
answer is cleaned of emoji, and a refusal detection step classifies the answer as
`not_found` or `answered`.

Two sentences added during development came from real failures: the "answer in your own
words" rule addressed an over-cautious refusal, and the citation rule addressed a page
number that the model copied from the wrong passage.

---

## 8. GUI Implementation

The interface is a Streamlit application (`app.py`) styled with `assets/styles.css` and
the native theme in `.streamlit/config.toml`.

**Palette:** navy `#142B45` (header, user bubbles, key labels), beige `#E8DCC8` (sidebar,
assistant bubbles, cards), burgundy `#762F43` (primary buttons, section accents,
reference border, status chips), light background `#F5F1E9`, dark text `#252A32`.
No other colours are used, except transparent variants of these colours.

**Sections:**

1. **Header** - the application name *University Textbook Assistant* and the subtitle
   *AI-Powered Learning Through Your Course Materials* in a navy card with a serif title
   (Source Serif 4) and sans-serif body text (Inter).
2. **Document Workspace (sidebar)** - PDF upload control; a new file is processed
   automatically with stage messages (extracting, chunking, embedding, indexing) and a
   success or error message.
3. **Document Status (sidebar)** - four rows with status dots: document uploaded (file
   name), text extraction (pages and characters, or OCR warning), embeddings generated
   (chunk count and model), and vector database ready (FAISS vector count). The Language
   Model panel shows the active provider and model, or a setup hint when no key is set.
4. **Chapter summary bar** - file name, page count, chunk count, embedding model, vector
   store.
5. **Conversation** - user messages in navy bubbles, assistant messages in beige bubbles
   with a status chip (Answered from chapter, Not in chapter, Outside scope, Setup needed,
   Error) and the model name. The question box is disabled until a chapter is indexed.
6. **References** - a separate box under every answer that has retrieved passages. It
   lists each passage with its page number, the source PDF name, the similarity score, and
   the excerpt, with a burgundy left border that distinguishes it from the answer text.
7. **Clear conversation** - removes the chat history but keeps the indexed chapter.

**Restrictions respected:** no logos, no emojis (also removed from model answers), no
decorative icons, no illustrations, and no animations in the custom design. Streamlit's
default toolbar, menu, and decoration are hidden. Built-in glyph icons of the upload
widget are hidden; the icon-only "Add files" control is shown as a text button. The only
remaining non-text elements are functional controls (the send button and the file remove
button).

**Conversation state:** messages are stored in `st.session_state.messages` as dictionaries
with role, text, status, model, and references. They are rendered in chronological order
after every rerun. Follow-up questions receive the last two turns. Uploading the same
chapter again keeps the conversation; uploading a different chapter replaces the index and
also keeps the conversation.

**Verification:** the application was started with the project virtual environment and
tested in a real browser on Windows: the sample chapter was uploaded (10 pages, 34 chunks,
FAISS ready), a question about gradient descent returned a grounded answer with page
citations and a References box (Pages 6 and 10), and the question "Who won the World Cup?"
returned the outside-scope message with a visible label. On the test machine port 8501 was
already used by another application, so the verification used port 8502; the project's
default port remains 8501.

---

## 9. Testing Methodology

Testing was done in layers, from single modules to the full interface:

1. **Import check.** Every module (`app`, `config.settings`, `utils.helpers`, all `rag`
   modules, `evaluation.evaluate`) was imported in the virtual environment without errors.
2. **PDF extraction tests.** The sample chapter produced 10 pages and 26,644 characters.
   Empty bytes, random bytes (corrupted file), a `.txt` name, a two-page blank PDF
   (scanned PDF), and an AES-encrypted PDF each produced the intended error message.
3. **Chunking tests.** 34 chunks were created; the longest was 998 characters (limit
   1000), the shortest 327; every chunk had `source`, an integer `page` from 1 to 10, and
   a unique `chunk_index`.
4. **Embedding and vector tests.** Vectors had 384 dimensions and unit length; the FAISS
   index reported 34 vectors and returned the expected page for a sample question.
5. **Pipeline behaviour tests.** Without an API key, a question after indexing returned
   status `llm_not_configured` with setup instructions and four references, and no
   exception. Re-indexing the same document hash returned `reused_existing_index = True`.
6. **Relevance gate calibration.** 16 test questions and 13 extra probes were retrieved
   without LLM calls; scores were recorded to choose the 0.30 threshold (Section 6).
7. **Evaluation.** `evaluation/evaluate.py` indexed the sample chapter and ran the 16
   questions in `evaluation/test_questions.json` against the real LLM. Each run took
   several minutes because of free-tier rate limits, which the retry logic handled.

**Evaluation questions:** 10 answerable questions (direct, definition, and multi-passage),
3 on-topic questions that the chapter does not answer (transfer learning, Apriori
algorithm, transformer self-attention), and 3 unrelated questions (World Cup, weather,
dinner recipe).

**Automated metrics** (computed by the script):

| Metric | Definition |
| --- | --- |
| Retrieval hit | at least one expected page was among the retrieved pages |
| Keyword coverage | share of expected keywords found in the answer (punctuation and hyphen insensitive) |
| Answer similarity | cosine similarity between MiniLM embeddings of the actual and expected answers |
| Groundedness | share of answer content words (light suffix stripping) that occur in the retrieved excerpts |
| Automated result | PASS / FAIL from the rules below |

Automated pass rules: an answerable question passes when the status is `answered`, the
retrieval hit is true, keyword coverage is at least 0.60, and groundedness is at least
0.55. A question that the chapter does not answer passes when the assistant refuses
(`not_found` from the LLM or `out_of_scope` from the gate). An unrelated question passes
only when the gate rejects it (`out_of_scope`).

**Manual review:** after the run, each answer was read and compared with the expected
answer and the chapter. The reviewer recorded `manual_result`, `manual_assessment`, and
`comments` in the CSV. These columns are clearly separate from the automated columns, and
`evaluate.py` keeps existing manual values when it runs again for the same question ids.

---

## 10. Evaluation Results

Final run: 26 December 2026, model `openai/gpt-oss-20b` via Groq, temperature 0.1, top-k 4,
gate 0.30, neighbour expansion on, 34 chunks. Full text of the questions and answers is in
`evaluation/evaluation_results.csv`.

| ID | Type | Expected pages | Retrieved pages | Top score | Keyword coverage | Answer similarity | Groundedness | Automated | Manual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q01 | answerable, direct | 1 | 1, 10 | 0.677 | 1.000 | 0.959 | 0.952 | PASS | PASS |
| Q02 | answerable, definition | 5 | 5, 10, 1 | 0.654 | 1.000 | 0.921 | 1.000 | PASS | PASS |
| Q03 | answerable, multi-passage | 2, 3, 4 | 1, 10 | 0.679 | 1.000 | 0.764 | 0.883 | FAIL | PASS |
| Q04 | answerable, definition | 2 | 2, 1 | 0.525 | 1.000 | 0.826 | 1.000 | PASS | PASS |
| Q05 | answerable, definition | 6 | 6, 10 | 0.767 | 0.800 | 0.836 | 0.932 | PASS | PASS |
| Q06 | answerable, multi-passage | 7 | 10, 7 | 0.578 | 1.000 | 0.791 | 0.986 | PASS | PASS |
| Q07 | answerable, multi-passage | 8 | 8, 10 | 0.693 | 1.000 | 0.832 | 0.873 | PASS | PASS |
| Q08 | answerable, multi-passage | 2, 3 | 3, 1, 2, 10 | 0.528 | 1.000 | 0.828 | 0.910 | PASS | PASS |
| Q09 | answerable, direct | 4 | 4, 5, 10 | 0.683 | 1.000 | 0.901 | 0.912 | PASS | PASS |
| Q10 | answerable, multi-passage | 8 | 8, 1, 9 | 0.468 | 1.000 | 0.768 | 0.913 | PASS | PASS |
| Q11 | on topic, not in chapter | - | 10, 1, 6 | 0.540 | - | - | - | PASS | PASS |
| Q12 | on topic, not in chapter | - | - | 0.236 | - | - | - | PASS | PASS |
| Q13 | on topic, not in chapter | - | 5, 9, 1 | 0.351 | - | - | - | PASS | PASS |
| Q14 | unrelated | - | - | 0.106 | - | - | - | PASS | PASS |
| Q15 | unrelated | - | - | 0.134 | - | - | - | PASS | PASS |
| Q16 | unrelated | - | - | 0.092 | - | - | - | PASS | PASS |

Summary (answerable questions: Q01-Q10):

| Measure | Result |
| --- | --- |
| Automated PASS / FAIL / NOT_RUN | 15 / 1 / 0 |
| Automated PASS by category | direct 2/2, definition 3/3, multi-passage 4/5, not in chapter 3/3, unrelated 3/3 |
| Retrieval hit rate | 9/10 |
| Mean top similarity | 0.625 |
| Mean keyword coverage | 0.980 |
| Mean answer similarity | 0.843 |
| Mean groundedness | 0.936 |
| Unrelated questions rejected by the gate | 3/3 |
| On-topic, not-in-chapter questions refused | 3/3 (2 by the LLM, 1 by the gate) |
| Manual review | 16/16 PASS |

Analysis:

- **Answerable questions.** Nine of ten questions passed every automated rule. The answers
  are short, contain the expected definitions, formulas (in plain text), and examples, and
  cite the correct pages. The groundedness mean of 0.936 shows that almost every content
  word of the answers comes from the retrieved passages.
- **Q03 (the one automated failure).** The question asks for the three main types of
  machine learning. The chapter explains them in Sections 3.2-3.4 (Pages 2-4), but the
  top-4 retrieval returned the introduction (Page 1) and the Key Terms and chapter summary
  (Pages 9-10, reached through neighbour expansion of the Page 10 chunk). The model
  answered correctly from the Key Terms on Page 10 and cited Page 10. The automated result
  is FAIL only because the expected pages (2, 3, 4) were not retrieved. The manual review
  marked the answer PASS and recorded the difference. The answer is nevertheless shorter
  than the full section text, so the retrieval weakness is real.
- **Earlier failures that were fixed.** In the first evaluation run, Q08 and Q09 were
  refused. The cause was that the needed sentences (the algorithm list on Page 2 and the
  ReLU sentence on Page 4) were in the chunk next to the retrieved chunk. After neighbour
  expansion was added, both questions pass with keyword coverage 1.000. Q13 had failed
  with an HTTP 429 error because of the free-tier token limit; retry logic now handles
  this.
- **Unsupported questions.** All three unrelated questions scored 0.092-0.134 and were
  stopped by the gate without an LLM call. Two of the three not-in-chapter questions
  passed the gate (0.540 and 0.351) and the LLM refused with "The information could not be
  found in the uploaded chapter." (Q13 used the wording "The question is outside the scope
  of the uploaded chapter."). Q12 (Apriori, 0.236) was below the gate and received the
  general scope message. In all six cases no unsupported answer was produced.
- **Manual observations.** Manual review confirmed the automated results and added notes:
  Q08 opens with "the two main types of machine learning" although the chapter describes
  three types (the comparison itself is correct); Q06 contains nested bullets in the raw
  text (the interface flattens them); Q13 uses a different refusal sentence.

The automated and manual results are different by design: the automated result answers
"were the expected pages retrieved and the expected keywords present?", while the manual
result answers "is this answer correct and grounded?". Q03 shows why both are reported.

---

## 11. Limitations and Possible Future Improvements

**Limitations**

1. **Retrieval can favour generic pages.** Short questions that contain words from the
   chapter title or the glossary can match the introduction or the Key Terms page instead
   of the section that explains the topic (Q03). The embedding model has a limited context
   (256 tokens per text) and does not model negation or fine distinctions well.
2. **Neighbour expansion adds noise.** It solves split sentences, but a merged window may
   include an adjacent paragraph that is not relevant. Its minimum score (0.30) is a fixed
   value, like the gate threshold, and both were tuned for this embedding model and this
   chapter. Other documents may need different values.
3. **The gate is a single similarity score.** Questions whose wording is far from the
   chapter vocabulary but whose topic is covered could be rejected (false out-of-scope),
   and on-topic questions near the threshold receive the general scope message instead of
   the specific "could not be found" sentence.
4. **LLM limits.** The free tier has a token-per-minute limit, answers are not fully
   deterministic, and the model sometimes ignores formatting rules (nested bullets) or
   paraphrases the refusal sentence. The LLM also sees only the retrieved passages; an
   answer needs all parts of the question to be present in them.
5. **No persistence.** The index lives in memory and is rebuilt on every server start. Only
   one chapter is indexed at a time, and scanned PDFs are not OCR-processed (they receive
   a clear message).
6. **Privacy.** Retrieved passages are sent to the external LLM provider. The chapter and
   its excerpts leave the local machine when a question is asked.
7. **Evaluation scope.** Sixteen questions on one chapter and one human reviewer are a
   reasonable course-project evaluation, not a statistical study. Keyword coverage,
   lexical groundedness, and answer similarity are proxies; they cannot prove that every
   statement is correct.

**Future improvements**

1. Add a reranker (cross-encoder) or hybrid BM25 + dense retrieval, and query expansion
   (for example generating a hypothetical answer or splitting a multi-part question into
   sub-queries) to improve questions such as Q03.
2. Use an adaptive top-k or maximal marginal relevance together with neighbour expansion to
   reduce repeated or irrelevant context.
3. Persist the FAISS index and chunk metadata to disk, keyed by the file hash, to avoid
   re-embedding after a restart and to support a library of several chapters with filters
   by chapter and section.
4. Add OCR (for example Tesseract or OCRmyPDF) for scanned PDFs.
5. Stream the answer token by token and add a "verify citations" step that checks that
   each quoted page really contains the cited sentence.
6. Support follow-up questions more robustly by rewriting the question with the
   conversation context before retrieval.
7. Offer a local model (Ollama) as the default option for privacy-sensitive courses, and
   warn users before text is sent to an external API.
8. Extend the evaluation with more questions per chapter, an LLM-as-judge comparison
   (clearly separated from human review), and repeated runs to measure variance.
