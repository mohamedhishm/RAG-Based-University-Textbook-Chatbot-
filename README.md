# RAG-Based University Textbook Chatbot

**University Textbook Assistant - AI-Powered Learning Through Your Course Materials**

A Streamlit application that lets a university student upload one textbook chapter in PDF
format and ask questions about its content. The assistant uses Retrieval-Augmented
Generation (RAG): it retrieves the most relevant passages from the uploaded chapter, passes
them to a Large Language Model (LLM), and returns an answer that is grounded in the
chapter and supported by page references.

The assistant behaves like an academic study assistant, not a general-purpose chatbot. It
answers only from the uploaded chapter. Questions that are unrelated to the chapter are
rejected before the LLM is called, and questions whose answer is missing from the chapter
receive an explicit "could not be found" reply.

---

## Main features

- PDF upload with page-by-page text extraction using PyMuPDF.
- Clear handling of empty, corrupted, password-protected, and scanned (image-only) PDFs.
  A scanned PDF receives an OCR message instead of an empty index.
- Overlapping text chunks (1000 characters, 200 overlap by default) with page metadata.
- Local embeddings with Hugging Face Sentence Transformers
  (`sentence-transformers/all-MiniLM-L6-v2`).
- FAISS vector database with cosine-similarity search and top-k retrieval (k = 4).
- Neighbour expansion: a retrieved chunk is merged with similar adjacent chunk(s) from the
  same page, so sentences that cross a chunk boundary stay together in the context.
- Modular LLM integration: Groq (default, free tier), OpenAI, OpenRouter, or a local
  Ollama server. All settings come from the environment; no key is stored in the code.
  Free-tier rate limits (HTTP 429) are retried automatically with the wait time that the
  provider suggests.
- Grounded answers with a strict system prompt, page citations, and a separate
  **References** box with the retrieved page numbers and textbook excerpts.
- Two-layer out-of-scope handling: an embedding-similarity gate that works without the
  LLM, and a system-prompt rule that refuses questions the chapter does not answer.
- Conversation history kept in Streamlit session state, with a **Clear conversation**
  button. Re-uploading the same chapter in the same session reuses the existing index
  and does not clear the chat.
- Document status panel: uploaded document, text extraction, embeddings, and vector
  database state.
- A setup message, not a crash, when the LLM API key is missing.
- Evaluation module with 16 test questions and a results CSV.

---

## Technologies used

| Area | Technology |
| --- | --- |
| Language | Python 3.10+ (this project was developed and tested on Python 3.14) |
| Interface | Streamlit |
| RAG orchestration | LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-huggingface`, `langchain-openai`, `langchain-ollama`) |
| Embeddings | Hugging Face Sentence Transformers, model `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database | FAISS (`faiss-cpu`) |
| PDF extraction | PyMuPDF |
| LLM | Groq API by default (`openai/gpt-oss-20b`), OpenAI-compatible clients for OpenAI and OpenRouter, or a local Ollama model |
| Configuration | python-dotenv |

No LangChain API marked as deprecated is used.

---

## Project structure

```
RAG-Based University Textbook Chatbot/
|
|-- app.py                        Streamlit interface (header, upload, chat, references, status)
|-- requirements.txt              Python dependencies
|-- README.md                     This file
|-- .env.example                  Template for environment configuration
|-- .gitignore                    Keeps .env and the virtual environment out of git
|
|-- .streamlit/
|   `-- config.toml               Streamlit theme (palette) and upload settings
|
|-- config/
|   `-- settings.py               All settings loaded from the environment
|
|-- rag/
|   |-- pdf_processor.py          PDF extraction and error detection (PyMuPDF)
|   |-- text_chunker.py           Overlapping chunking with page metadata (LangChain)
|   |-- embeddings.py             Sentence Transformers embeddings with a small cache
|   |-- vector_store.py           FAISS index: build, search, cosine scores
|   |-- retriever.py              Top-k retrieval and the relevance gate
|   |-- llm_handler.py            Provider selection, API-key handling, LLM calls
|   `-- rag_pipeline.py           End-to-end pipeline, prompts, answer statuses
|
|-- evaluation/
|   |-- test_questions.json       16 evaluation questions (answerable, unsupported, unrelated)
|   |-- evaluate.py               Evaluation runner (retrieval and answer metrics)
|   `-- evaluation_results.csv    Actual results of the last run
|
|-- utils/
|   `-- helpers.py                Hashing, HTML escaping, Markdown-to-HTML, text helpers
|
|-- assets/
|   `-- styles.css                Navy / beige / burgundy theme
|
|-- data/
|   `-- sample_chapter.pdf        Sample textbook chapter used for testing and evaluation
|
`-- docs/
    `-- project_report.md         Academic project report
```

---

## Installation

Requirements: Windows, macOS, or Linux, Python 3.10 or newer, and an internet connection
for the first start (the embedding model is downloaded once from Hugging Face).

On Windows (PowerShell or Git Bash), from the project folder:

```bash
py -m venv venv
venv\Scripts\activate            # Git Bash: source venv/Scripts/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Note: on the machine where this project was built, `venv` was created with
> `py -3.14 -m venv venv --system-site-packages` because Python 3.14 already had the large
> `torch` package installed. With a clean Python installation, a normal
> `python -m venv venv` followed by `pip install -r requirements.txt` installs everything
> the project needs.

The first start loads `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB). It is cached
after that, so later starts work offline for embeddings.

---

## Environment configuration

1. Copy the template:

   ```bash
   cp .env.example .env
   ```

2. Create a free API key at <https://console.groq.com/keys> and paste it into `.env`:

   ```dotenv
   LLM_PROVIDER=groq
   LLM_MODEL=openai/gpt-oss-20b
   GROQ_API_KEY=your_key_here
   ```

3. Restart the app. The sidebar shows **Language Model: Ready - Groq / openai/gpt-oss-20b**
   when the key is read.

Never commit the `.env` file. It is listed in `.gitignore`. The template `.env.example`
contains no real key.

### Supported LLM providers

| `LLM_PROVIDER` | API key variable | Default model | Notes |
| --- | --- | --- | --- |
| `groq` (default) | `GROQ_API_KEY` | `openai/gpt-oss-20b` | Free tier, fast, OpenAI-compatible |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` | Uses the official OpenAI endpoint (or `OPENAI_BASE_URL`) |
| `openrouter` | `OPENROUTER_API_KEY` | `openai/gpt-4o-mini` | Access to many models with one key |
| `ollama` | none | `llama3.2` | Local model via `OLLAMA_BASE_URL` (`http://localhost:11434`) |

To use another model, change `LLM_PROVIDER` and `LLM_MODEL` in `.env`. The rest of the
code does not change. If Groq retires the default model, pick another model from
<https://console.groq.com/docs/models>.

### All settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq` | LLM provider (`groq`, `openai`, `openrouter`, `ollama`) |
| `LLM_MODEL` | provider default | Chat model name |
| `GROQ_API_KEY` / `OPENAI_API_KEY` / `OPENROUTER_API_KEY` | empty | Provider credentials |
| `LLM_BASE_URL` | provider default | Optional endpoint override |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature |
| `LLM_MAX_TOKENS` | `900` | Maximum length of a generated answer |
| `LLM_REQUEST_TIMEOUT` | `60` | Request timeout in seconds |
| `LLM_HISTORY_TURNS` | `2` | Earlier question/answer turns sent with a follow-up question |
| `LLM_REASONING_EFFORT` | `low` | Reasoning effort for Groq gpt-oss models: `low`, `medium`, `high`, or empty for the provider default |
| `LLM_RATE_LIMIT_RETRIES` | `3` | Extra attempts after a rate-limit (HTTP 429) response |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence Transformers model |
| `EMBEDDING_DEVICE` | `cpu` | `cpu` or `cuda` |
| `CHUNK_SIZE` | `1000` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `200` | Shared characters between neighbouring chunks |
| `TOP_K` | `4` | Number of chunks retrieved per question |
| `MIN_RELEVANCE_SCORE` | `0.30` | Cosine-similarity gate for out-of-scope questions |
| `EXPAND_NEIGHBORS` | `true` | Merge the adjacent chunk (same page) into a retrieved chunk when it is similar enough |
| `NEIGHBOR_MIN_SCORE` | `0.30` | Minimum cosine similarity for adding a neighbour chunk |

### What works without an API key

Upload, text extraction, chunking, embeddings, FAISS indexing, retrieval, the relevance
gate, the out-of-scope message, and the **References** box work without any key. When a
question passes the gate but no key is set, the assistant shows step-by-step setup
instructions instead of an answer. Answer generation (and the answer-related evaluation
metrics) needs a key.

---

## How to run the application

```bash
streamlit run app.py
```

Open <http://localhost:8501>. The sidebar contains the upload area and the status panels;
the main area contains the conversation.

---

## How to upload and process a PDF

1. Open the sidebar section **Document Workspace**.
2. Click **Browse files**, select one textbook chapter in PDF format, and wait. The app
   processes a new file automatically and shows the current stage:
   - Extracting text from the PDF pages
   - Splitting the text into overlapping chunks
   - Generating embeddings for the chunks
   - Building the FAISS vector index
3. On success, a message confirms the page count and chunk count, and **Document Status**
   shows: document uploaded, text extraction complete, embeddings generated, and vector
   database ready. The chat box becomes enabled.
4. On failure, an error message explains the cause:
   - **Scanned / image-only PDF:** the app asks for a PDF with a text layer (OCR is
     required) and does not index the file.
   - **Password-protected PDF:** the app asks to remove the password.
   - **Corrupted or non-PDF file:** the app reports that the file could not be read.
   - **Empty file:** the app reports that the file is empty.
5. Uploading the same file again in the same session reuses the existing index (no new
   embeddings) and keeps the conversation. Uploading a different chapter replaces the
   index and also keeps the conversation.

The text-extraction step records the page number of every chunk, so all references use the
original PDF page numbers (1-based).

---

## How to interact with the chatbot

- Type a question in the box at the bottom and press Enter. Questions are disabled until a
  chapter is indexed.
- The question appears in a navy bubble. The answer appears in a beige bubble with a
  status label:
  - **Answered from chapter** - the answer comes from the retrieved passages and cites
    pages, for example `(Page 6)`.
  - **Not in chapter** - the question is related to the chapter, but the chapter does not
    contain the answer. The assistant says that the information could not be found.
  - **Outside scope** - the question is unrelated to the chapter. It was rejected by the
    relevance gate before any LLM call.
  - **Setup needed** - no LLM API key is configured; setup steps are shown.
  - **Error** - the LLM request failed; the message explains why.
- Under every answer with retrieved passages, a separate **References** box lists each
  retrieved excerpt with its page number, the source PDF name, and the similarity score.
- Earlier questions and answers stay visible in chronological order during the session.
- **Clear conversation** removes the chat history but keeps the indexed chapter.
- Follow-up questions work because the last two turns are sent with the prompt.

---

## Out-of-scope question handling

The project does not rely only on the LLM to decide whether a question is relevant:

1. **Relevance gate (no LLM).** The question is embedded with the same model as the
   chunks. The best cosine similarity between the question and the indexed chunks must
   reach `MIN_RELEVANCE_SCORE` (default `0.30`). If it does not, the assistant returns the
   fixed out-of-scope message and makes no LLM call. Unrelated questions such as "Who won
   the World Cup?" or "What is the weather today?" score far below this value.
2. **Grounded refusal (LLM with strict prompt).** If the gate accepts the question but the
   retrieved passages do not contain the answer (for example, a related topic that the
   chapter does not cover), the system prompt requires the exact sentence
   "The information could not be found in the uploaded chapter." The pipeline recognizes
   this refusal and marks the message **Not in chapter**.

The gate threshold and the similarity scores of the evaluation questions are listed in the
evaluation results and in `docs/project_report.md`.

---

## How the RAG pipeline works

```mermaid
flowchart TD
    A[PDF chapter upload] --> B[PyMuPDF text extraction per page]
    B --> C[Chunking: 1000 characters, 200 overlap, page metadata]
    C --> D[Sentence Transformers embeddings]
    D --> E[(FAISS vector index)]
    Q[Student question] --> F[Question embedding]
    F --> G[Top-k similarity search, k = 4]
    E --> G
    G --> H{Relevance gate: top score >= 0.30}
    H -- No --> I[Out-of-scope message - no LLM call]
    H -- Yes --> J[Build context with page numbers]
    J --> K[LLM with strict grounded system prompt]
    K --> L{Refusal detected?}
    L -- Yes --> M[Not found in chapter message]
    L -- No --> N[Grounded answer with page citations]
    N --> O[References: pages, source, excerpts]
    M --> O
```

Pipeline stages:

1. **PDF upload and extraction** (`rag/pdf_processor.py`): PyMuPDF reads the text layer of
   each page and returns `PDFPage(number, text)` objects.
2. **Text chunking** (`rag/text_chunker.py`): each page is split with LangChain
   `RecursiveCharacterTextSplitter` (configurable size and overlap). Chunks never cross
   page boundaries, so page metadata stays exact.
3. **Embeddings** (`rag/embeddings.py`): `HuggingFaceEmbeddings` with the
   all-MiniLM-L6-v2 model, L2-normalised vectors, and an in-memory cache that avoids
   embedding the same text twice.
4. **Vector database** (`rag/vector_store.py`): `faiss.IndexFlatIP` over normalised
   vectors. Inner product equals cosine similarity. The store keeps the LangChain
   `Document` of each vector for metadata.
5. **Retrieval** (`rag/retriever.py`): embeds the question, ranks every chunk by cosine
   similarity, keeps the top-k chunks, and applies the relevance gate. It then merges
   each retrieved chunk with the chunk before or after it on the same page when that
   neighbour also reaches `NEIGHBOR_MIN_SCORE`; overlapping text between the chunks is
   removed once. The primary chunk is shown in the References box, while the LLM receives
   the continuous text.
6. **Answer generation** (`rag/llm_handler.py`, `rag/rag_pipeline.py`): builds a prompt
   with numbered context passages (`[Page 3 | file.pdf] ...`), the last two conversation
   turns, the question, and a strict system prompt. The answer is cleaned of emojis and
   checked for a refusal.

---

## How to run the evaluation tests

The evaluation uses `data/sample_chapter.pdf`, a 10-page sample textbook chapter
(*Chapter 3: Introduction to Machine Learning*) written for this project, and
`evaluation/test_questions.json` with 16 questions:

- 10 answerable questions (direct, definition, and multi-passage),
- 3 on-topic questions that the chapter does not answer (transfer learning, Apriori,
  transformers / self-attention),
- 3 unrelated questions (World Cup, weather, dinner recipe).

Run (answer generation needs the API key):

```bash
venv\Scripts\activate            # Git Bash: source venv/Scripts/activate
python evaluation/evaluate.py
```

Options: `--pdf`, `--questions`, `--output` (defaults: `data/sample_chapter.pdf`,
`evaluation/test_questions.json`, `evaluation/evaluation_results.csv`).

The script prints per-question results and a summary, and writes
`evaluation/evaluation_results.csv`.

### Automated metrics

| Metric | Applies to | Definition |
| --- | --- | --- |
| `retrieval_hit` | answerable | At least one expected page was among the retrieved pages |
| `keyword_coverage` | answerable | Share of expected keywords found in the answer (punctuation and hyphen insensitive) |
| `answer_similarity` | answerable | Cosine similarity between Sentence Transformer embeddings of the actual and expected answers |
| `groundedness` | answerable | Share of answer content words (after light suffix stripping) that appear in the retrieved excerpts |
| `automated_result` | all | `PASS` when the rules below hold, else `FAIL`; `NOT_RUN` when no LLM key is configured |

Automated pass rules:

- **Answerable:** status `answered`, retrieval hit, keyword coverage >= 0.60, groundedness
  >= 0.55, no pipeline error.
- **Not in chapter:** the assistant refuses to answer: status `not_found` (the LLM returned
  the required refusal sentence) or `out_of_scope` (the relevance gate rejected the
  question before the LLM call).
- **Unrelated:** status `out_of_scope` (rejected by the relevance gate).

### Manual review

The columns `manual_result`, `manual_assessment`, and `comments` are filled by a human
reviewer after reading each answer in the CSV (accuracy, relevance, and whether the answer
is supported by the chapter). When `evaluate.py` runs again for the same question ids, the
existing manual values are kept, so automated and manual results stay separate.

## Evaluation results (final run, 26 December 2026)

Configuration: `data/sample_chapter.pdf` (10 pages, 34 chunks), `TOP_K=4`,
`MIN_RELEVANCE_SCORE=0.30`, neighbour expansion on, model `openai/gpt-oss-20b` via Groq.
Full questions and answers are in `evaluation/evaluation_results.csv`.

| Measure | Result |
| --- | --- |
| Automated PASS / FAIL / NOT_RUN (16 questions) | 15 / 1 / 0 |
| Automated PASS by category | direct 2/2, definition 3/3, multi-passage 4/5, not in chapter 3/3, unrelated 3/3 |
| Retrieval hit rate (answerable) | 9 / 10 |
| Mean top similarity (answerable) | 0.625 |
| Mean keyword coverage (answerable) | 0.980 |
| Mean answer similarity (answerable) | 0.843 |
| Mean groundedness (answerable) | 0.936 |
| Unrelated questions rejected by the gate | 3 / 3 (top similarity 0.092 - 0.134) |
| On-topic, not-in-chapter questions refused | 3 / 3 (2 by the LLM refusal, 1 by the gate) |
| Manual review after reading the answers | 16 / 16 PASS |

Notes:

- **Q03** ("three main types of machine learning") is the only automated FAIL. The answer
  is correct and cites Page 10 (Key Terms), but the expected pages were 2-4 (Sections
  3.2-3.4). Top-4 retrieval returned Page 1 and Page 10 instead of those sections. The
  manual reviewer marked the answer PASS and recorded the retrieval weakness as a comment.
- **Q12** ("Apriori algorithm") scored 0.236 and was rejected by the gate before the LLM
  call, so the reply is the general scope message. **Q11** and **Q13** passed the gate and
  the LLM refused them. All three refusals are accepted as correct.
- **Q08** and **Q09** were refused in the first run because the needed sentences were in
  the neighbouring chunk on the same page. Neighbour expansion was added after that
  finding, and both questions now pass with keyword coverage 1.000.
- Free-tier LLM answers can vary slightly between runs. The manual columns of the CSV are
  filled by a human reviewer and are kept when `evaluate.py` runs again.

See `docs/project_report.md` (Section 10) for the full analysis.

---

## Troubleshooting

| Problem | Solution |
| --- | --- |
| "Answer generation is not configured" | Add `GROQ_API_KEY` to `.env`, then restart the app. |
| LLM request failed (401) | The key is wrong or expired. Create a new key at the provider console. |
| LLM request failed (404) | The model name is not available on your account. Change `LLM_MODEL`. |
| First start is slow | The embedding model (about 90 MB) is downloaded once from Hugging Face. |
| Scanned PDF message | The PDF has no text layer. Use OCR first or upload an export with selectable text. |
| Groq rate limit | Wait a moment and ask again, or set another `LLM_MODEL`. |
