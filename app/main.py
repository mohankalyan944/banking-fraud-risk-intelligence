import csv
import io
import json
from datetime import datetime

from fastapi import Depends, FastAPI, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal, engine, get_db
from app.ml import assess, load_or_train
from app.models import AuditEvent, Base, RiskAssessment, Review, ReviewOutcome, Transaction
from app.schemas import (
    AssessmentOut,
    AnalyticsSummary,
    HealthOut,
    ImportResult,
    ReviewCreate,
    ReviewOut,
    TransactionDetail,
    TransactionPage,
)


Base.metadata.create_all(bind=engine)
model, model_metrics = load_or_train()

app = FastAPI(title="AI Fraud Detection & Risk Intelligence", version="1.0.0")


def risk_band(score: float) -> str:
    if score >= settings.risk_high_threshold:
        return "high"
    if score >= settings.risk_medium_threshold:
        return "medium"
    return "low"


@app.get("/health", response_model=HealthOut)
def health():
    db = SessionLocal()
    try:
        db.execute(select(Transaction).limit(1))
        return {"status": "ok", "database": "ready", "model": model_metrics["model_version"]}
    except Exception:
        raise HTTPException(status_code=503, detail="Database unavailable")
    finally:
        db.close()


@app.post("/transactions/import", response_model=ImportResult)
async def import_transactions(file: UploadFile, db: Session = Depends(get_db)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "A CSV file is required")
    content = await file.read()
    if len(content) > 5_000_000:
        raise HTTPException(413, "CSV exceeds 5 MB limit")
    try:
        text = content.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
    except UnicodeDecodeError:
        raise HTTPException(400, "CSV must be UTF-8 encoded")

    required = {"transaction_ref", "transaction_time", "amount", "currency", "merchant_category", "channel", "customer_token"}
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise HTTPException(400, f"Missing required columns: {sorted(required - set(reader.fieldnames or []))}")

    accepted = 0
    rejected = []
    seen = set()
    for row_number, row in enumerate(reader, start=2):
        errors = []
        ref = (row.get("transaction_ref") or "").strip()
        if not ref:
            errors.append("transaction_ref is required")
        if ref in seen:
            errors.append("duplicate transaction_ref in file")
        seen.add(ref)
        if db.scalar(select(Transaction).where(Transaction.transaction_ref == ref)):
            errors.append("transaction_ref already exists")
        try:
            amount = float(row.get("amount") or "")
            if amount < 0:
                errors.append("amount must be non-negative")
        except ValueError:
            amount = 0
            errors.append("amount must be numeric")
        try:
            transaction_time = datetime.fromisoformat((row.get("transaction_time") or "").replace("Z", "+00:00"))
        except ValueError:
            transaction_time = None
            errors.append("transaction_time must be ISO-8601")
        currency = (row.get("currency") or "").strip()
        if len(currency) != 3:
            errors.append("currency must be a 3-letter code")
        if errors:
            rejected.append({"row": row_number, "errors": errors})
            continue
        db.add(Transaction(transaction_ref=ref, transaction_time=transaction_time, amount=amount,
                           currency=currency.upper(), merchant_category=(row.get("merchant_category") or "").strip(),
                           channel=(row.get("channel") or "").strip(), customer_token=(row.get("customer_token") or "").strip()))
        accepted += 1
    db.commit()
    return {"accepted": accepted, "rejected": rejected}


@app.get("/transactions", response_model=TransactionPage)
def list_transactions(risk_band_filter: str | None = Query(None, alias="risk_band"),
                      review_status: str | None = None, page: int = Query(1, ge=1),
                      page_size: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    transactions = db.scalars(select(Transaction).order_by(Transaction.id.desc()).offset((page - 1) * page_size).limit(page_size)).all()
    items = []
    for transaction in transactions:
        assessment = db.scalar(select(RiskAssessment).where(RiskAssessment.transaction_id == transaction.id).order_by(RiskAssessment.id.desc()))
        if risk_band_filter and (not assessment or assessment.risk_band != risk_band_filter):
            continue
        review = db.scalar(select(Review).where(Review.transaction_id == transaction.id).order_by(Review.id.desc()))
        status = review.outcome.value if review else "unreviewed"
        if review_status and status != review_status:
            continue
        items.append({"id": transaction.id, "transaction_ref": transaction.transaction_ref,
                      "transaction_time": transaction.transaction_time, "amount": transaction.amount,
                      "currency": transaction.currency, "merchant_category": transaction.merchant_category,
                      "channel": transaction.channel, "risk_band": assessment.risk_band if assessment else None,
                      "score": assessment.score if assessment else None, "review_status": status})
    return {"page": page, "page_size": page_size, "items": items}


@app.get("/transactions/{transaction_id}", response_model=TransactionDetail)
def transaction_detail(transaction_id: int, db: Session = Depends(get_db)):
    transaction = db.get(Transaction, transaction_id)
    if not transaction:
        raise HTTPException(404, "Transaction not found")
    assessment = db.scalar(select(RiskAssessment).where(RiskAssessment.transaction_id == transaction_id).order_by(RiskAssessment.id.desc()))
    reviews = db.scalars(select(Review).where(Review.transaction_id == transaction_id).order_by(Review.id.desc())).all()
    return {"transaction": transaction, "assessment": None if not assessment else
            {**{"id": assessment.id, "model_version": assessment.model_version, "score": assessment.score,
                "risk_band": assessment.risk_band, "assessed_at": assessment.assessed_at},
             "reason_codes": json.loads(assessment.reason_codes)},
            "reviews": [{"id": r.id, "reviewer_id": r.reviewer_id, "outcome": r.outcome.value,
                         "notes": r.notes, "reviewed_at": r.reviewed_at} for r in reviews]}


@app.post("/transactions/{transaction_id}/assess", response_model=AssessmentOut)
def assess_transaction(transaction_id: int, db: Session = Depends(get_db)):
    transaction = db.get(Transaction, transaction_id)
    if not transaction:
        raise HTTPException(404, "Transaction not found")
    score, reasons = assess(model, transaction.amount, transaction.merchant_category, transaction.channel)
    assessment = RiskAssessment(transaction_id=transaction_id, model_version=model_metrics["model_version"],
                                score=score, risk_band=risk_band(score), reason_codes=json.dumps(reasons))
    db.add(assessment)
    db.commit()
    db.refresh(assessment)
    return {"id": assessment.id, "model_version": assessment.model_version, "score": assessment.score,
            "risk_band": assessment.risk_band, "reason_codes": reasons,
            "assessed_at": assessment.assessed_at}


@app.post("/transactions/{transaction_id}/reviews", response_model=ReviewOut)
def create_review(transaction_id: int, payload: ReviewCreate, db: Session = Depends(get_db)):
    transaction = db.get(Transaction, transaction_id)
    if not transaction:
        raise HTTPException(404, "Transaction not found")
    outcome = ReviewOutcome(payload.outcome)
    previous = db.scalar(select(Review).where(Review.transaction_id == transaction_id).order_by(Review.id.desc()))
    review = Review(transaction_id=transaction_id, reviewer_id=payload.reviewer_id,
                    outcome=outcome, notes=payload.notes)
    db.add(review)
    db.flush()
    db.add(AuditEvent(actor_id=review.reviewer_id, entity_type="transaction", entity_id=str(transaction_id),
                      action="review_status_change", old_value=previous.outcome.value if previous else "unreviewed",
                      new_value=outcome.value))
    db.commit()
    db.refresh(review)
    return {"id": review.id, "reviewer_id": review.reviewer_id, "outcome": review.outcome.value,
            "notes": review.notes, "reviewed_at": review.reviewed_at}


@app.get("/analytics/summary", response_model=AnalyticsSummary)
def analytics_summary(db: Session = Depends(get_db)):
    transactions = db.scalars(select(Transaction)).all()
    assessments = db.scalars(select(RiskAssessment)).all()
    distributions = {band: sum(a.risk_band == band for a in assessments) for band in ("low", "medium", "high")}
    return {"total_transactions": len(transactions), "assessed_transactions": len(assessments),
            "flagged_count": distributions["high"] + distributions["medium"], "risk_distribution": distributions}


@app.get("/model/metrics")
def model_metrics_endpoint():
    return model_metrics
