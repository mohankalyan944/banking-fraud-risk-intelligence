# Banking Fraud Detection & Risk Intelligence

A portfolio learning application for ingesting synthetic transactions, applying a baseline risk model, exposing analyst APIs and reviewing suspicious records.

> This is an educational prototype, not a production fraud-prevention or regulatory-compliant system. Scores are not proof of fraud.

## Architecture

CSV → validation/import → SQLAlchemy/PostgreSQL (SQLite locally) → FastAPI → risk model + reason signals → analyst dashboard.

## Local setup

Requires Python 3.11+.

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for API documentation.

In a second terminal:

```powershell
streamlit run dashboard/app.py
```

Open http://localhost:8501.

## Demo workflow

1. Upload `data/sample_transactions.csv` via `POST /transactions/import` in Swagger.
2. List transactions from `GET /transactions`.
3. Assess an imported transaction with `POST /transactions/{id}/assess`.
4. Submit a review with `POST /transactions/{id}/reviews`.
5. Inspect updated summary and model metrics.

Example review body:

```json
{"reviewer_id":"demo-analyst","outcome":"needs_review","notes":"Synthetic demo record"}
```

## PostgreSQL/Docker

```powershell
docker compose up --build
```

The compose API uses PostgreSQL. Set `DATABASE_URL` in `.env` or the environment for another PostgreSQL instance.

## Tests

```powershell
pytest -q
```

## Supplied synthetic dataset evaluation

[data/synthetic_transactions_20.csv](data/synthetic_transactions_20.csv) contains the representative 20-row,
labelled dataset supplied for the initial ML-system test. Run the time-ordered holdout evaluation with:

```powershell
python scripts/evaluate_dataset.py
```

This demonstration currently reports perfect held-out metrics on five rows, but the result is not evidence of
real-world performance. The 20-row dataset is too small and may encode simple hand-crafted patterns.

## Model and limitations

The baseline is trained on synthetic demonstration data. Isolation Forest code support is included in the training artifact, while the served demo score uses Logistic Regression. Metrics are returned from `GET /model/metrics`. No production fraud labels or real customer data are used.
