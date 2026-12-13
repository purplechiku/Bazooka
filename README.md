<div align="center">

![Bazooka Sentiment Analyser animated flocking birds header](bazooka_birds_banner.gif)

  <a href="#what-makes-this-project-stand-out">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=18&duration=3200&pause=900&color=D946EF&center=true&vCenter=true&width=720&lines=91.10%25+Accuracy+on+IMDB+50K+in+0.88s+on+CPU;Aspect-Based+Sentiment+Analysis+for+Movies+%26+Tech;Hinglish+Code-Mixed+Normalization+Engine;Live+Social+Stream+%26+Batch+CSV+Analytics" alt="Animated feature highlights" />
  </a>
</div>

A production-grade, state-of-the-art Natural Language Processing (NLP) system benchmarking classical machine learning algorithms on the **IMDB 50K Dataset** with sub-millisecond CPU inference, aspect-based sentiment extraction, Hinglish code-mixed normalization, and live social stream monitoring.

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:F472B6,50:E879F9,100:D946EF&height=3&animation=twinkling" width="100%" alt="" />
</p>

## What Makes This Project Stand Out?

1. **Aspect-Based Sentiment Analysis (ABSA):**
   - Breaks down multi-clause reviews into distinct facets instead of assigning a single label.
   - **Movie Domain:** Evaluates *Acting, Story/Plot, Direction, Cinematography, Music, and Pacing*.
   - **Tech Product Domain:** Evaluates *Battery, Camera, Performance, Display, Build/Design, and Price*.
   - Example: *"Acting was phenomenal but plot was terrible"* $\rightarrow$ **Acting: Positive (95%) | Plot: Negative (91%)**.

2. **Hinglish (Hindi-English Code-Mixed) Sentiment Engine:**
   - Detects and normalizes colloquial Hinglish reviews (e.g., *"Bhai movie bilkul bakwas thi, total time waste"* or *"Acting bahut mast thi, paisa wasool"*).
   - Maps colloquial terms into normalized polar tokens before TF-IDF vectorization without needing heavy transformers.

3. **Three-Class Output (Positive / Neutral / Negative) with Confidence Gauge:**
   - Detects borderline, mixed, or ambiguous reviews within an adjustable confidence sensitivity margin instead of forcing extreme binary predictions.
   - Interactive Plotly Gauge Meter showing probability and classification region.

4. **Live Social Media Sentiment Stream (YouTube, Reddit, Web Reviews):**
   - Real-time sentiment breakdown for trending movies (*Dune 2*, *Oppenheimer*, *iPhone 16 Pro*) across public social feeds.
   - Interactive Plotly Donut Charts and Polarity Trajectory Timelines.

5. **Batch CSV Review Upload & Analytics Dashboard:**
   - Upload any CSV file with reviews; processes thousands of entries in seconds.
   - Provides summary metrics, sentiment distribution histogram, and one-click annotated CSV export.

6. **Strict Rigor — Zero Data Leakage:**
   - 80/20 stratified split (`random_state=42`).
   - `TfidfVectorizer(ngram_range=(1, 2), max_features=50000)` fitted **strictly on training data**.
   - Negations (`not`, `never`, `no`, `n't`) explicitly preserved during stopword filtering.

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:D946EF,50:E879F9,100:F472B6&height=3&animation=twinkling" width="100%" alt="" />
</p>

## Benchmark Results

All models evaluated on **10,000 held-out test reviews**:

| Model | Accuracy | Precision | Recall | F1-Score | Training Time |
|---|:---:|:---:|:---:|:---:|:---:|
| **Linear SVM (`LinearSVC`)** | **91.10%** | **0.9085** | **0.9140** | **0.9113** | **0.88s** |
| **Logistic Regression** | 90.77% | 0.9001 | 0.9172 | 0.9086 | 0.57s |
| **Multinomial Naive Bayes** | 88.42% | 0.8792 | 0.8908 | 0.8850 | 0.12s |

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:F472B6,50:E879F9,100:D946EF&height=3&animation=twinkling" width="100%" alt="" />
</p>

## Project Structure

```text
sentiment-analyser/
├── data/
│   └── reviews.csv                     # IMDB 50K reviews dataset (review, sentiment)
├── notebooks/
│   └── exploration.ipynb               # EDA: class balance, lengths, top words per class
├── src/
│   ├── preprocess.py                   # clean_text() with negation retention & lemmatization
│   ├── train.py                        # Pipeline: 80/20 split, TF-IDF, training, evaluation
│   ├── predict.py                      # 3-class predict_sentiment() with Platt-scaling confidence
│   ├── hinglish.py                     # Hinglish detection & normalization layer
│   ├── aspect.py                       # Aspect-Based Sentiment Analysis (ABSA) engine
│   └── live_data.py                    # Live web review feed & social stream fetcher
├── models/
│   ├── best_model.joblib               # Serialized Linear SVM model
│   ├── tfidf_vectorizer.joblib         # Serialized TF-IDF vectorizer (50k features)
│   └── model_info.json                 # Model metadata & evaluation metrics
├── reports/
│   ├── model_comparison.csv            # Tabular metrics across all models
│   ├── model_comparison_chart.png      # Performance comparison bar chart
│   ├── cm_linear_svm.png               # Linear SVM confusion matrix
│   ├── cm_logistic_regression.png      # Logistic Regression confusion matrix
│   └── cm_multinomial_naive_bayes.png  # Naive Bayes confusion matrix
├── app.py                              # High-performance FastAPI REST API backend
├── frontend/                           # React + JavaScript frontend (Vite & Vanta Birds)
│   ├── src/components/                 # Modern glassmorphic tab components & Vanta background
│   └── package.json                    # Frontend dependencies
├── requirements.txt                    # Pinned Python dependencies (FastAPI, Uvicorn, Scikit-Learn)
└── README.md                           # Documentation and technical architecture guide
```

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:D946EF,50:E879F9,100:F472B6&height=3&animation=twinkling" width="100%" alt="" />
</p>

## Installation & Setup

### 1. Create and Activate Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:F472B6,50:E879F9,100:D946EF&height=3&animation=twinkling" width="100%" alt="" />
</p>

## Running the System

### 1. Train / Re-train Models
```bash
python src/train.py
```
*Generates metrics in `reports/model_comparison.csv` and serialized models in `models/`.*

### 2. Test Predictions via Command Line
```bash
python src/predict.py
```

### 3. Launch the FastAPI Backend API
```bash
python app.py
```
*Starts the FastAPI REST server on **`http://localhost:8000`** (interactive docs at `http://localhost:8000/docs`).*

### 4. Launch the React Frontend (Vite)
```bash
cd frontend
npm install
npm run dev
```
*Open your browser at **`http://localhost:5173`** to access the interactive Sentimix web application with dynamic Vanta 3D Birds background.*

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:D946EF,50:E879F9,100:F472B6&height=3&animation=twinkling" width="100%" alt="" />
</p>

## Web App Features (4 Interactive Tabs)

1. **Live Sentence Analyser:**
   - 3-Class output with Plotly Gauge Meter.
   - Real-time Hinglish detection indicator.
   - Sequential NLP pipeline inspection (Raw $\rightarrow$ Hinglish Translation $\rightarrow$ Cleaned Tokens $\rightarrow$ TF-IDF).
2. **Aspect-Based Sentiment Analysis (ABSA):**
   - Multi-aspect polarity bar chart and clause breakdown for Movies & Tech Products.
3. **Live Social Streams:**
   - Real-time YouTube / Reddit / Web sentiment distribution donut chart & polarity trendline.
4. **Batch CSV Analytics:**
   - Drag-and-drop review CSV, view summary statistics, and export annotated predictions.

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=0:F472B6,50:E879F9,100:D946EF&height=3&animation=twinkling" width="100%" alt="" />
</p>

## Architecture & Technical Design Decisions

1. **Why use Classical ML instead of Transformers (BERT / LLMs)?**
   - Classical ML with TF-IDF provides **91.1% accuracy** while running in **0.88 seconds** on standard CPU hardware with zero GPU requirements and minimal memory footprint. In production, this allows classifying tens of thousands of reviews per second.
2. **Why is negation preservation critical in stopword removal?**
   - Standard NLTK stopword lists remove `'not'`, turning *"not good"* into *"good"*, causing disastrous false-positive misclassifications. We explicitly protected negations and paired them with bi-gram TF-IDF so phrases like *"not good"* form distinct features.
3. **How do you extract confidence from a Linear SVM?**
   - Unlike Logistic Regression, `LinearSVC` does not have a native `predict_proba`. We extract the geometric signed margin distance via `decision_function()` and pass it through a **Platt-scaling logistic sigmoid transformation** $P(y=1) = \frac{1}{1 + e^{-f(x)}}$.
4. **How does Hinglish sentiment detection work without retraining?**
   - Our architecture uses an intelligent lexical transliteration and normalization layer that maps colloquial Hinglish markers (e.g., *bakwas*, *mast*, *paisa wasool*) to standardized polar tokens before TF-IDF vectorization, preserving semantic intent within the 50k vocabulary.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:fffef0,50:E879F9,100:D946EF&height=80&section=footer&animation=fadeIn" width="100%" alt="" />
