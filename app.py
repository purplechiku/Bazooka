"""
FastAPI Backend for Sentimix Sentiment Analysis Intelligence Suite.
Replaces previous Streamlit frontend with a high-performance RESTful API
serving the React + JavaScript frontend.
"""

import os
import sys
import io
import json
import pandas as pd
import numpy as np
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import clean_text
from src.predict import predict_sentiment, predict_sentiment_details, load_artifacts
from src.hinglish import detect_hinglish, normalize_hinglish
from src.aspect import extract_aspect_sentiment, ASPECT_TAXONOMY
from src.live_data import get_social_stream, fetch_live_web_feed

from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-warm model & vectorizer in memory on startup."""
    try:
        load_artifacts()
        print("ML Model and TF-IDF Vectorizer loaded successfully into memory.")
    except Exception as e:
        print(f"Warning on startup artifact loading: {e}")
    yield

app = FastAPI(
    title="Bazooka Sentiment Analyser API",
    description="High-performance NLP REST API powered by TF-IDF & Linear SVM (Classical ML)",
    version="2.0.0",
    lifespan=lifespan
)

# Enable CORS for React frontend (Vite default is localhost:5173 or any port)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Models
class PredictRequest(BaseModel):
    text: str
    three_class: bool = True
    neutral_threshold: float = 0.54

class AspectRequest(BaseModel):
    text: str
    domain: str = "movie"
    three_class: bool = True
    neutral_threshold: float = 0.54


@app.get("/api/health")
def health_check():
    """Health check endpoint and basic model metadata."""
    model_info_path = os.path.join(PROJECT_ROOT, "models", "model_info.json")
    info = {}
    if os.path.exists(model_info_path):
        with open(model_info_path, "r", encoding="utf-8") as f:
            info = json.load(f)

    return {
        "status": "healthy",
        "service": "Bazooka NLP Engine",
        "best_model": info.get("best_model_name", "Linear SVM"),
        "metrics": info.get("metrics", {}),
        "max_features": info.get("max_features", 50000)
    }


@app.post("/api/predict")
def predict_endpoint(req: PredictRequest):
    """Predict sentiment details for a single sentence or review."""
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Text field cannot be empty.")

    res = predict_sentiment_details(
        req.text,
        three_class=req.three_class,
        neutral_threshold=req.neutral_threshold
    )
    return res


@app.post("/api/aspect")
def aspect_endpoint(req: AspectRequest):
    """Aspect-based sentiment analysis for Movie or Tech Product reviews."""
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Text field cannot be empty.")

    aspect_results = extract_aspect_sentiment(
        req.text,
        domain=req.domain,
        predict_fn=lambda txt: predict_sentiment(
            txt,
            three_class=req.three_class,
            neutral_threshold=req.neutral_threshold
        )
    )

    # Calculate overall aspect stats
    results_with_score = []
    for item in aspect_results:
        conf = item["confidence"]
        lbl = item["sentiment"]
        score = conf if lbl == "Positive" else (-conf if lbl == "Negative" else 0.0)
        results_with_score.append({
            **item,
            "score": round(score, 3)
        })

    return {
        "domain": req.domain,
        "aspects": results_with_score,
        "total_detected": len(results_with_score)
    }


@app.get("/api/streams")
def get_streams(
    topic: str = Query("Dune: Part Two"),
    source: str = Query("curated"),
    three_class: bool = Query(True),
    neutral_threshold: float = Query(0.54)
):
    """Fetch social media comments and run sentiment predictions."""
    fetch_online = (source == "live")
    social_df = get_social_stream(topic, fetch_online=fetch_online)

    if social_df.empty:
        return {"items": [], "stats": {"total": 0, "positive": 0, "negative": 0, "neutral": 0}}

    records = social_df.to_dict(orient="records")
    analyzed_items = []

    pos_count = 0
    neg_count = 0
    neu_count = 0

    for idx, item in enumerate(records):
        text_content = str(item.get("text", ""))
        pred = predict_sentiment_details(
            text_content,
            three_class=three_class,
            neutral_threshold=neutral_threshold
        )
        sentiment = pred["label"]
        if sentiment == "Positive":
            pos_count += 1
        elif sentiment == "Negative":
            neg_count += 1
        else:
            neu_count += 1

        analyzed_items.append({
            "id": idx + 1,
            "source": item.get("source", "Social"),
            "author": item.get("author", "User"),
            "text": text_content,
            "likes": int(item.get("likes", 0)),
            "sentiment": sentiment,
            "confidence": pred["confidence"],
            "polarity": pred["polarity"]
        })

    total = len(analyzed_items)
    stats = {
        "total": total,
        "positive": pos_count,
        "negative": neg_count,
        "neutral": neu_count,
        "positive_pct": round((pos_count / total * 100) if total else 0, 1),
        "negative_pct": round((neg_count / total * 100) if total else 0, 1),
        "neutral_pct": round((neu_count / total * 100) if total else 0, 1)
    }

    return {"items": analyzed_items, "stats": stats}


@app.post("/api/batch")
async def batch_predict(
    file: Optional[UploadFile] = File(None),
    use_demo: bool = Form(False),
    three_class: bool = Form(True),
    neutral_threshold: float = Form(0.54)
):
    """Process a batch of reviews via CSV upload or demo dataset."""
    df = None
    if file and file.filename:
        content = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {str(e)}")
    elif use_demo:
        demo_path = os.path.join(PROJECT_ROOT, "data", "reviews.csv")
        if os.path.exists(demo_path):
            df = pd.read_csv(demo_path).sample(n=25, random_state=42).copy()
        else:
            raise HTTPException(status_code=404, detail="Demo dataset reviews.csv not found.")
    else:
        raise HTTPException(status_code=400, detail="Provide a CSV file or set use_demo=true.")

    if df is None or df.empty:
        raise HTTPException(status_code=400, detail="The dataset is empty.")

    # Detect text column
    possible_cols = ["review", "text", "Review", "Text", "content", "comment"]
    target_col = None
    for col in possible_cols:
        if col in df.columns:
            target_col = col
            break
    if not target_col:
        target_col = df.columns[0]

    # Limit to maximum 100 rows for interactive responsiveness
    df_sample = df.head(100).copy()

    predictions = []
    for val in df_sample[target_col]:
        p = predict_sentiment_details(str(val), three_class=three_class, neutral_threshold=neutral_threshold)
        predictions.append(p)

    df_sample["Predicted_Sentiment"] = [p["label"] for p in predictions]
    df_sample["Confidence"] = [p["confidence"] for p in predictions]
    df_sample["Is_Hinglish"] = [p["is_hinglish"] for p in predictions]
    df_sample["Polarity"] = [p["polarity"] for p in predictions]

    total = len(df_sample)
    pos_count = int((df_sample["Predicted_Sentiment"] == "Positive").sum())
    neg_count = int((df_sample["Predicted_Sentiment"] == "Negative").sum())
    neu_count = int((df_sample["Predicted_Sentiment"] == "Neutral").sum())
    avg_conf = float(df_sample["Confidence"].mean() * 100) if total > 0 else 0.0

    rows = []
    for idx, r in df_sample.iterrows():
        rows.append({
            "id": idx + 1,
            "text": str(r[target_col]),
            "sentiment": r["Predicted_Sentiment"],
            "confidence": round(r["Confidence"], 4),
            "is_hinglish": bool(r["Is_Hinglish"]),
            "polarity": round(r["Polarity"], 4)
        })

    return {
        "text_column": target_col,
        "stats": {
            "total": total,
            "positive": pos_count,
            "negative": neg_count,
            "neutral": neu_count,
            "positive_pct": round((pos_count / total * 100) if total else 0, 1),
            "negative_pct": round((neg_count / total * 100) if total else 0, 1),
            "neutral_pct": round((neu_count / total * 100) if total else 0, 1),
            "avg_confidence": round(avg_conf, 1)
        },
        "rows": rows
    }


@app.get("/api/benchmarks")
def get_benchmarks():
    """Retrieve model performance benchmarks and metadata."""
    comp_path = os.path.join(PROJECT_ROOT, "reports", "model_comparison.csv")
    models_data = []
    if os.path.exists(comp_path):
        comp_df = pd.read_csv(comp_path)
        models_data = comp_df.to_dict(orient="records")

    return {
        "benchmarks": models_data,
        "best_model": "Linear SVM",
        "dataset": "IMDB 50K Movie Reviews",
        "vocabulary_size": "50,000 TF-IDF Bi-grams"
    }


@app.get("/api/reports/{filename}")
def get_report_image(filename: str):
    """Serve confusion matrix or chart report images."""
    allowed = [
        "cm_linear_svm.png",
        "cm_logistic_regression.png",
        "cm_multinomial_naive_bayes.png",
        "model_comparison_chart.png"
    ]
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Report image not found.")

    img_path = os.path.join(PROJECT_ROOT, "reports", filename)
    if not os.path.exists(img_path):
        raise HTTPException(status_code=404, detail="File does not exist on disk.")

    return FileResponse(img_path, media_type="image/png")


if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Starting Sentimix FastAPI REST API Server on http://localhost:8000")
    print("=" * 60)
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
