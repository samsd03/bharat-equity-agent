# Indian Equity Filings Assistant

A portfolio RAG prototype for finding information in annual reports from Indian listed companies. It lets a user ask a question in natural language, retrieves relevant report excerpts, and asks an LLM to answer from those excerpts with citations to the company, source PDF, and page.

## Use case

Annual reports are long and dense. This project explores whether retrieval-augmented generation can help investors, analysts, students, and researchers locate and understand reported facts without searching hundreds of PDF pages manually.

Example questions:

- What was HDFC Bank's net revenue in FY 2025-26?
- What was ICICI Bank's standalone capital adequacy ratio?
- What risks did Infosys identify?
- How many subscribers did Reliance Digital Services report?

The assistant is intended to help users navigate source documents. It does **not** make investment recommendations, predict returns, or replace reading the cited report.

## What the prototype does

1. Extracts annual-report PDF pages and splits text into overlapping chunks.
2. Indexes the chunks in a persistent Chroma collection using sentence-transformer embeddings.
3. Combines semantic retrieval with lexical matching to rank relevant excerpts.
4. Sends the question and cited excerpts to an LLM for a source-grounded answer.
5. Displays source company, PDF filename, and page number; users can filter by company.
6. Tries Groq first and falls back to Gemini if the primary provider fails.

The current sample covers FY 2025-26 reports for HDFC Bank, ICICI Bank, Infosys, Reliance, and TCS.

## Current status and limitations

This is an experimental portfolio project, not a production-grade financial research service. On the same 30-question retrieval benchmark and index, hybrid lexical/semantic ranking improved unfiltered Hit@5 from **20% to 43.33%** and company-filtered Hit@5 from **30% to 60%**. Unfiltered MRR@5 rose from **10.28% to 29.17%**; company-filtered MRR@5 rose from **13.28% to 40.61%**. Hit@5 measures whether the expected report page appears in the top five results; these are retrieval metrics, not answer-accuracy scores. A recent five-question answer sample scored **80% correctness**, and the model has inconsistently abstained on an ICICI ratio question even when relevant evidence was retrieved. These preliminary results are small and should not be treated as a reliability guarantee.

Answers can be incomplete or incorrect. Check every answer against its cited report page. The app displays an investment-not-advice disclaimer.

## Run locally (Windows / PowerShell)

Requirements: Python 3.12 and API keys for Groq and Gemini.

```powershell
python -m venv env
env\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your provider keys to `.env`, then start Streamlit:

```powershell
env\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

The app opens at `http://localhost:8501`. The embedding model is downloaded the first time retrieval runs.

## Build or refresh the report index

Place PDFs under `data\raw\<company>\*.pdf`, then run:

```powershell
env\Scripts\python.exe src\ingestion\extract_pdfs.py
env\Scripts\python.exe src\ingestion\chunk_documents.py
env\Scripts\python.exe src\retrieval\build_index.py
```

The default Chroma index is stored under `data\chroma`. Do not commit raw reports, processed report text, the local index, or `.env`.

## Run with Docker

Create `.env` as described above, then:

```powershell
docker compose up --build
```

The app is available at `http://localhost:8501`. The current Docker image includes the Chroma index; production hosting should provide persistent storage if the index needs to be updated without rebuilding the image.

## Evaluate retrieval

Run the 30-question retrieval benchmark:

```powershell
env\Scripts\python.exe src\evaluation\evaluate_retrieval.py --k 5
```

To restrict each query to its known company:

```powershell
env\Scripts\python.exe src\evaluation\evaluate_retrieval.py --k 5 --company-filter
```

The report includes Hit@K and mean reciprocal rank (MRR), overall and per company. Questions, expected answers, companies, and source pages are in `data\evaluation\retrieval_questions.json`.

## Evaluate generated answers

This evaluator makes LLM calls both to generate answers and to judge them. Start with a small sample to limit provider usage:

```powershell
env\Scripts\python.exe src\evaluation\evaluate_answers.py --per-company 1 --limit 5 --tier fast --judge-tier fast
```

Options:

- `--max-questions N`: evaluate the first N questions.
- `--per-company N`: evaluate up to N questions for each company.
- `--company icici`: evaluate only a company's questions; repeat the flag to select multiple companies.
- `--limit N`: retrieve N chunks per question; this does not set the number of questions.

The evaluator reports faithfulness, relevance, and correctness. Provider rate limits may interrupt or slow evaluation runs.

## API configuration

`.env.example` lists the required variables:

- `GROQ_API_KEY`
- `GEMINI_API_KEY`

Keep real keys in `.env` locally or in the hosting provider's secret manager. Never commit `.env` or put keys in the Docker image, source files, or documentation.
