import os

os.environ["DATABASE_URL"] = "sqlite:///./test_fraud.db"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.database import SessionLocal, engine
from app.main import app
from app.models import AuditEvent, Base


@pytest.fixture(autouse=True)
def clean_database():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["database"] == "ready"


def test_import_validates_rows_and_persists_valid_rows(client):
    csv_data = (
        "transaction_ref,transaction_time,amount,currency,merchant_category,channel,customer_token\n"
        "TEST-1,2026-01-01T10:00:00Z,10.00,USD,grocery,pos,C1\n"
        "TEST-2,not-a-date,-1,US,grocery,pos,C2\n"
    )
    response = client.post("/transactions/import", files={"file": ("transactions.csv", csv_data, "text/csv")})

    assert response.status_code == 200
    body = response.json()
    assert body["accepted"] == 1
    assert body["rejected"][0]["row"] == 3

    page = client.get("/transactions").json()
    assert page["page"] == 1
    assert len(page["items"]) == 1
    assert page["items"][0]["transaction_ref"] == "TEST-1"


def test_duplicate_import_reference_is_rejected(client):
    csv_data = (
        "transaction_ref,transaction_time,amount,currency,merchant_category,channel,customer_token\n"
        "DUP-1,2026-01-01T10:00:00Z,10.00,USD,grocery,pos,C1\n"
        "DUP-1,2026-01-01T11:00:00Z,11.00,USD,grocery,pos,C2\n"
    )
    response = client.post("/transactions/import", files={"file": ("transactions.csv", csv_data, "text/csv")})

    assert response.status_code == 200
    assert response.json()["accepted"] == 1
    assert response.json()["rejected"][0]["row"] == 3


def test_assess_review_detail_and_audit_workflow(client):
    csv_data = (
        "transaction_ref,transaction_time,amount,currency,merchant_category,channel,customer_token\n"
        "RISK-1,2026-01-01T10:00:00Z,15000.00,USD,crypto,internet,C1\n"
    )
    assert client.post("/transactions/import", files={"file": ("transactions.csv", csv_data, "text/csv")}).status_code == 200

    page = client.get("/transactions").json()
    transaction_id = page["items"][0]["id"]

    assessment = client.post(f"/transactions/{transaction_id}/assess")
    assert assessment.status_code == 200
    assessment_body = assessment.json()
    assert assessment_body["risk_band"] in {"low", "medium", "high"}
    assert "UNUSUAL_AMOUNT" in assessment_body["reason_codes"]

    review = client.post(
        f"/transactions/{transaction_id}/reviews",
        json={"reviewer_id": "analyst-1", "outcome": "needs_review", "notes": "Check this synthetic record"},
    )
    assert review.status_code == 200
    assert review.json()["outcome"] == "needs_review"

    detail = client.get(f"/transactions/{transaction_id}")
    assert detail.status_code == 200
    assert detail.json()["assessment"]["model_version"]
    assert detail.json()["reviews"][0]["reviewer_id"] == "analyst-1"

    with SessionLocal() as db:
        events = db.scalars(select(AuditEvent).where(AuditEvent.entity_id == str(transaction_id))).all()
    assert len(events) == 1
    assert events[0].new_value == "needs_review"


def test_invalid_review_outcome_is_rejected_by_schema(client):
    csv_data = (
        "transaction_ref,transaction_time,amount,currency,merchant_category,channel,customer_token\n"
        "TEST-REVIEW,2026-01-01T10:00:00Z,10.00,USD,grocery,pos,C1\n"
    )
    client.post("/transactions/import", files={"file": ("transactions.csv", csv_data, "text/csv")})
    transaction_id = client.get("/transactions").json()["items"][0]["id"]

    response = client.post(
        f"/transactions/{transaction_id}/reviews",
        json={"reviewer_id": "analyst-1", "outcome": "invalid"},
    )
    assert response.status_code == 422


def test_invalid_file_extension_is_rejected(client):
    response = client.post(
        "/transactions/import",
        files={"file": ("transactions.txt", "not,a,csv\n", "text/plain")},
    )
    assert response.status_code == 400
