## Retrieval evaluation

Run the 30-question retrieval baseline:

```powershell
env\Scripts\python.exe src\evaluation\evaluate_retrieval.py --k 5
```

For a company-aware baseline:

```powershell
env\Scripts\python.exe src\evaluation\evaluate_retrieval.py --k 5 --company-filter
```

The evaluation reports Hit@K and MRR overall and by company. Ground-truth questions and source pages are stored in `data/evaluation/retrieval_questions.json`.

To evaluate generated answer faithfulness, relevance, and correctness, configure API keys and run:

```powershell
env\Scripts\python.exe src\evaluation\evaluate_answers.py --max-questions 1 --limit 3 --tier fast --judge-tier fast
```

`--max-questions` controls the number of evaluation questions; `--limit` controls retrieved chunks per question.
Use `--per-company 1` to sample one question per company instead of taking the first N questions.
Use `--company icici --max-questions 1` to target the first ICICI question in the set.

## API configuration

Copy `.env.example` to `.env`, then set the provider keys:

```powershell
Copy-Item .env.example .env
```

Required variables:

- `GROQ_API_KEY`
- `GEMINI_API_KEY`

Do not commit `.env` or add real API keys to Docker, source files, or documentation.