# Project Progress

## Goal

Build an Indian listed-company filings assistant using LLM, RAG and agent features.

## Completed

### Project setup

- Created a Python virtual environment named `env`.
- Added Groq and Gemini API configuration.
- Added a provider fallback wrapper in `llm/client.py`.
- Added a Streamlit chat interface in `app/streamlit_app.py`.
- Added project dependencies to `requirements.txt`.
- Added `RAG_Agent_30_Day_Plan.docx` to `.gitignore`.

### LLM provider setup

- Groq is the primary provider.
  - Fast model: `openai/gpt-oss-20b`
  - Strong model: `openai/gpt-oss-120b`
- Gemini is the fallback provider.
  - Fast model: `gemini-3.5-flash-lite`
  - Strong model: `gemini-3.6-flash`
- Verified that Groq and Gemini calls work.
- Verified that the Streamlit app can send prompts and receive responses.

### Annual-report data

Downloaded five annual reports into `data/raw/`:

| Company | PDF pages | Extracted text |
|---|---:|---:|
| HDFC Bank | 629 | 628 pages |
| ICICI Bank | 510 | 510 pages |
| Infosys | 383 | 382 pages |
| Reliance | 147 | 147 pages |
| TCS | 360 | 360 pages |

### PDF extraction

- Added `src/ingestion/extract_pdfs.py`.
- Installed PyMuPDF.
- Extracted every report page into JSON files under `data/processed/`.
- Each JSON record includes company, year, source filename, page number and text.
- Extracted 2,029 pages with text.

### Text chunking

- Added `src/ingestion/chunk_documents.py`.
- Used 1,200-character chunks with a 200-character overlap.
- Preserved company, year, source filename and page number on every chunk.

| Company | Chunk count |
|---|---:|
| HDFC Bank | 2,052 |
| ICICI Bank | 1,574 |
| Infosys | 1,420 |
| Reliance | 1,038 |
| TCS | 1,223 |
| **Total** | **7,307** |

## Next step

### Embeddings and vector search

- Added `src/retrieval/build_index.py`.
- Installed `sentence-transformers==5.2.2` and `chromadb==1.5.0`.
- Generated embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Built a persistent Chroma collection containing all 7,307 chunks.
- Verified a test query for “What risks did Infosys identify?” returned Infosys results with PDF page metadata.
- Added `src/retrieval/search.py` for direct CLI retrieval and optional company filtering.
- Connected retrieval to the Streamlit chat interface.
- Streamlit now sends retrieved annual-report excerpts to the LLM and displays source company, filename and page number.
- Verified an Infosys cyber-security answer against the source PDF on pages 134 and 147.

### Retrieval status

- A local RAG prototype is working at `http://127.0.0.1:8501`.
- The current UI includes model-tier selection, company filtering, retrieved-chunk selection and citation display.
- Retrieval currently uses 1,200-character chunks with 200-character overlap.
- Created a 30-question retrieval evaluation set in `data/evaluation/retrieval_questions.json`.
- Added `src/evaluation/evaluate_retrieval.py` to measure Hit@K and MRR.
- Initial unfiltered baseline: Hit@5 = 20%, MRR@5 = 10.28%.
- Company-filtered baseline: Hit@5 = 30%, MRR@5 = 13.28%.
- Added lexical/semantic reranking in `src/retrieval/search.py`; the retrieval evaluator now tests the same search path used by the app.
- Current hybrid retrieval after ground-truth clarification: unfiltered Hit@5 = 43.33%, MRR@5 = 29.17%; company-filtered Hit@5 = 60%, MRR@5 = 40.61%.
- Confirmed HDFC Bank net revenue question retrieves the expected report excerpt on page 16.
- Three-question answer evaluation: faithfulness 66.67%, relevance 100%, correctness 66.67%.
- The HDFC profit-after-tax error came from retrieved page 355, a standalone cash-flow statement reported in thousands; it ranked ahead of the clearer amount in crore on page 16, which fell outside the top three.
- Follow-up: prioritize answer-bearing excerpts with clear units and validate unit preservation; rerun with a retrieval limit sufficient to include the page-16 evidence.
- Re-ran the same three questions with five retrieved chunks: faithfulness 100%, relevance 100%, correctness 100%. The PAT answer used the clear crore figure from page 16.
- Groq still returned HTTP 429 during the five-chunk run, but provider fallback allowed the full evaluation to complete.
- Five-company sample (`--per-company 1 --limit 5`): faithfulness 100%, relevance 100%, correctness 80%.
- The ICICI mismatch was an ambiguous evaluation question: the generated 17.05% was the consolidated ratio, while the reference 17.18% is the standalone ratio. Updated the ground-truth question to explicitly request the standalone ratio and anchored it to the standalone financial-statement page.
- The judge sometimes returns boolean fields as JSON strings; the evaluator now parses `"true"`/`"false"` explicitly instead of treating any non-empty string as true.
- Re-ran the clarified five-company sample: faithfulness 80%, relevance 100%, correctness 80%. The ICICI answer abstained even though the retrieved context contained the 17.18% standalone ratio, so this is now an evidence-use/generation failure rather than a gold-question ambiguity.
- Groq returned repeated HTTP 429 responses during the run, but provider fallback completed the evaluation.
- Added a shared answer-generation prompt used by both Streamlit and answer evaluation. It instructs the model to inspect all excerpts, preserve units/reporting basis, prefer directly stated figures, and abstain only when evidence is absent.
- Added `--company` filtering for targeted answer-evaluation runs.
- Targeted ICICI rerun after the prompt update: faithfulness 100%, relevance 100%, correctness 100%; it returned 17.18% and cited the source page.
- Cross-company rerun after the prompt update: faithfulness 80%, relevance 80%, correctness 80%. ICICI again abstained despite the 17.18% excerpt appearing in evidence; the targeted single-question run did answer correctly, indicating inconsistent model behavior across runs.
- The cross-company run also exposed judge responses that omit the optional `reason` field. The evaluator now warns and records a null reason while still requiring valid faithfulness, relevance, and correctness values.
- A temporary 800-character chunk experiment was started but stopped because embedding rebuild did not complete promptly.

## Deployment preparation

### Deployment still requires

- [ ] Run the 30-question answer faithfulness and relevance evaluator.
- [x] Verify HDFC profit-after-tax answer and unit handling with five retrieved chunks.
- [x] Added `--per-company` sampling to the answer evaluator for representative cross-company batches.
- [ ] Investigate inconsistent model abstention on ICICI ratio when the value is present in evidence; consider selecting fewer, more focused excerpts.
- [x] Improved answer prompt and verified the ICICI standalone ratio case.
- [ ] Test retrieval quality after fixing HDFC and ICICI source ranking.
- [ ] Add consistent provider, retrieval, and application error handling.
- [x] Added focused retrieval reranking and source-citation metadata tests.
- [ ] Add Streamlit startup and LLM fallback tests.
- [x] Build and run the Docker image locally; Streamlit health endpoint returned HTTP 200.
- [x] Verified container retrieval returns the HDFC page 16 result and the Chroma collection contains 7,307 chunks.
- [x] Restarted the container; health remained HTTP 200 and all 7,307 chunks remained available.
- [ ] Configure and verify external persistent storage for Chroma on the production host; local Chroma data is copied into the image, so index updates require a new image unless a persistent volume is configured.
- [ ] Confirm the hosting platform supports persistent storage and model downloads.
- [ ] Review data size, memory, CPU, API costs, and rate limits.
- [ ] Add API cost controls and usage limits.
- [x] Confirm the investment-not-advice disclaimer is visible in the app.
- [ ] Add usage guidance and a way to report incorrect answers.
- [ ] Add CI to run tests before deployment.
- [ ] Record the demo, architecture, evaluation results, and deployment instructions.

### Completed quality and configuration work

- [x] Added prompt-length and input validation.
- [x] Added unit tests for PDF extraction and chunking.
- [x] Added answer faithfulness and relevance evaluation tooling.
- [x] Started Docker Desktop and confirmed the Linux Engine is running.
- [x] Built the Docker image and smoke-tested the running container.
- [x] Added retrieval and citation tests.

### Answer evaluation run limitation

- The full 30-question answer-quality evaluation has not completed; an initial attempt hit provider limits.
- Groq returned HTTP 429 because the selected model exceeded the organization's 8,000 tokens-per-minute limit.
- Gemini fallback returned a timeout followed by HTTP 503.
- The evaluation makes separate LLM calls for generating and judging each answer, so 30 questions can exceed current provider limits.
- `--limit` is the number of chunks retrieved per question, not the number of questions. A run with `--limit 3` still processes all 30 questions.
- The reduced-chunk run continued to receive Groq HTTP 429 responses.
- The evaluator now supports `--max-questions` to bound the actual question count, a fast judge tier, and evidence truncation to 6,000 characters.
- Provider retries now honor `Retry-After` and token-reset headers (and provider-provided retry timing in the error message) up to 60 seconds.
- A one-question run completed with judge faithfulness = 100% and relevance = 100%; however, its answer abstained on HDFC Bank net revenue even though the expected figure exists on report page 16.
- This demonstrates that faithfulness/relevance scores assess the answer against retrieved excerpts, not whether retrieval found the gold answer. Treat this run as a retrieval miss, not a successful correctness result.
- Added reference-answer correctness scoring to the evaluator.
- Re-ran the one-question case after the retrieval improvement: faithfulness = 100%, relevance = 100%, correctness = 100%; generated answer cites HDFC Bank report page 16.
- The full 30-question answer-quality evaluation remains pending.

### Recommended deployment sequence

1. Complete a basic evaluation baseline.
2. Add Docker configuration for Streamlit.
3. Confirm the container runs locally.
4. Add unit tests for PDF extraction, chunking and retrieval.
5. Deploy Streamlit to a free hosting tier.
6. Verify the public app can load the Chroma index and API keys.
7. Record a demo and add architecture and results to the README.

### Deployment configuration added

- Added `Dockerfile` for the Streamlit application.
- Added `docker-compose.yml` to run the app on port 8501 and load `.env`.
- Added `.dockerignore` to exclude virtual environments, secrets, raw PDFs and extracted JSON.

### Secret configuration added

- API keys are loaded from environment variables by `llm/client.py`.
- Added `.env.example` as a safe configuration template.
- `.env` and other local environment files are excluded from Git.
- Missing provider keys now produce a clear provider configuration error instead of a raw `KeyError`.

### Windows Docker setup

- Docker Desktop and Docker Compose are installed.
- Windows reported that the Virtual Machine Platform feature was disabled.
- Virtual Machine Platform was enabled successfully.
- WSL was updated to version 3.0.5.
- Rebooted Windows and started the Docker Linux Engine.
- Built and smoke-tested the image; health check returned HTTP 200.
