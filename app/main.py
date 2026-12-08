import sqlite3
import statistics
from collections import defaultdict
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.database import get_db, init_db
from app.ml.engine import FinSightMLEngine
from app.models import ChatRequest, FeedbackRequest
from app.services.copilot import ask_financial_copilot
from app.services.parser import generate_demo_transactions, normalize_bank_csv

init_db()

app = FastAPI(
    title="FinSight AI Expense Analyzer API",
    description="AI-powered personal finance analytics, NLP categorization, anomaly detection, forecasting, and local NLP-to-SQL copilot.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ml_engine = FinSightMLEngine()


def _ingest_records(records: list[dict], db: sqlite3.Connection):
    db.execute("DELETE FROM transactions")

    descriptions = [r["description"] for r in records]
    amounts = [r["amount"] for r in records]

    predictions = ml_engine.predict_categories(descriptions)
    anomalies = ml_engine.detect_anomalies(amounts)
    recurring_flags = ml_engine.detect_recurring(records)

    rows_to_insert = []
    for idx, rec in enumerate(records):
        cat, conf = predictions[idx]
        rows_to_insert.append((
            rec["date"],
            rec["description"],
            rec["amount"],
            cat,
            conf,
            int(anomalies[idx]),
            int(recurring_flags[idx]),
        ))

    db.executemany(
        """
        INSERT INTO transactions (date, description, amount, category, confidence, is_anomaly, is_recurring)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows_to_insert,
    )
    db.commit()


def _ensure_seeded(db: sqlite3.Connection):
    count = db.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    if count == 0:
        records = generate_demo_transactions(days=180)
        _ingest_records(records, db)


@app.get("/")
def root():
    return {
        "service": "FinSight AI Backend v2",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/api/demo")
def load_demo_data(db: sqlite3.Connection = Depends(get_db)):
    records = generate_demo_transactions(days=180)
    _ingest_records(records, db)
    return {"message": "Demo dataset loaded successfully", "transactions_count": len(records)}


@app.post("/api/upload")
async def upload_bank_csv(file: UploadFile = File(...), db: sqlite3.Connection = Depends(get_db)):
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
    content = await file.read()
    try:
        records = normalize_bank_csv(content)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))

    _ingest_records(records, db)
    return {"message": f"Processed {len(records)} transactions", "transactions_count": len(records)}


@app.get("/api/analytics")
def get_dashboard_analytics(db: sqlite3.Connection = Depends(get_db)):
    _ensure_seeded(db)
    rows = db.execute("SELECT * FROM transactions").fetchall()

    records = [
        {
            "id": r["id"],
            "date": r["date"],
            "description": r["description"],
            "amount": r["amount"],
            "category": r["category"],
            "confidence": r["confidence"],
            "is_anomaly": bool(r["is_anomaly"]),
            "is_recurring": bool(r["is_recurring"]),
        }
        for r in rows
    ]

    cat_totals: dict[str, float] = defaultdict(float)
    month_totals: dict[str, float] = defaultdict(float)
    sub_groups: dict[tuple[str, str], list[float]] = defaultdict(list)

    for r in records:
        cat_totals[r["category"]] += r["amount"]
        month_totals[r["date"][:7]] += r["amount"]
        if r["is_recurring"]:
            sub_groups[(r["description"], r["category"])].append(r["amount"])

    category_breakdown = sorted(
        [{"category": k, "amount": round(v, 2)} for k, v in cat_totals.items()],
        key=lambda x: x["amount"],
        reverse=True,
    )

    monthly_trend = sorted(
        [{"month": k, "amount": round(v, 2)} for k, v in month_totals.items()],
        key=lambda x: x["month"],
    )

    anomalies = [r for r in records if r["is_anomaly"]]
    subscriptions = [
        {"description": desc, "category": cat, "monthly_cost": round(statistics.mean(amts), 2)}
        for (desc, cat), amts in sub_groups.items()
    ]

    forecast = ml_engine.forecast_next_30_days(records)
    amounts = [r["amount"] for r in records]

    return {
        "empty": False,
        "kpis": {
            "total_spend": round(sum(amounts), 2),
            "transaction_count": len(records),
            "avg_transaction": round(statistics.mean(amounts), 2),
            "anomaly_count": len(anomalies),
            "projected_next_30d": forecast["projected_30d_total"],
        },
        "category_breakdown": category_breakdown,
        "monthly_trend": monthly_trend,
        "anomalies": anomalies,
        "subscriptions": subscriptions,
        "forecast_series": forecast["daily_forecast"],
    }


@app.get("/api/transactions")
def list_transactions(db: sqlite3.Connection = Depends(get_db)):
    _ensure_seeded(db)
    rows = db.execute("SELECT * FROM transactions ORDER BY date DESC").fetchall()
    return [
        {
            "id": r["id"],
            "date": r["date"],
            "description": r["description"],
            "amount": r["amount"],
            "category": r["category"],
            "confidence": r["confidence"],
            "is_anomaly": bool(r["is_anomaly"]),
            "is_recurring": bool(r["is_recurring"]),
        }
        for r in rows
    ]


@app.post("/api/feedback")
def submit_category_feedback(payload: FeedbackRequest, db: sqlite3.Connection = Depends(get_db)):
    _ensure_seeded(db)
    row = db.execute("SELECT * FROM transactions WHERE id = ?", (payload.transaction_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Transaction not found")

    db.execute(
        "INSERT INTO category_feedback (description, corrected_category) VALUES (?, ?)",
        (row["description"], payload.corrected_category),
    )
    db.execute(
        "UPDATE transactions SET category = ?, confidence = 1.0 WHERE id = ?",
        (payload.corrected_category, payload.transaction_id),
    )
    db.commit()

    feedback_rows = db.execute("SELECT description, corrected_category FROM category_feedback").fetchall()
    extra_samples = [(r["description"], r["corrected_category"]) for r in feedback_rows]
    ml_engine.train(extra_samples=extra_samples)

    return {"message": "Category updated and ML classifier retrained."}


@app.post("/api/chat")
def chat_with_copilot(payload: ChatRequest, db: sqlite3.Connection = Depends(get_db)):
    _ensure_seeded(db)
    return ask_financial_copilot(payload.question, db)