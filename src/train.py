"""
Model Training & Evaluation Pipeline for Sentiment Analysis.

This script executes the machine learning training pipeline:
1. Loads the IMDB 50K movie reviews dataset (data/reviews.csv).
2. Cleans raw reviews using src.preprocess.clean_text.
3. Performs an 80/20 stratified train-test split (random_state=42).
4. Extracts features using TfidfVectorizer (ngram_range=(1, 2), max_features=50000),
   fitted STRICTLY on training data to prevent data leakage.
5. Trains 3 classical classifiers:
   - Multinomial Naive Bayes
   - Logistic Regression
   - Linear Support Vector Machine (LinearSVC)
6. Evaluates each model: Accuracy, Precision, Recall, F1-Score, Confusion Matrix.
7. Saves comparison metrics to reports/model_comparison.csv and confusion matrix plots to reports/.
8. Saves the best model (by F1-score) and the TF-IDF vectorizer to models/ via joblib.
"""

import os
import sys

# Ensure UTF-8 output encoding on Windows console/piped output
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

import json
import time
import pandas as pd

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import clean_text


def load_dataset(filepath=None):
    """
    Loads the dataset from data/reviews.csv (or data/IMDB Dataset.csv as fallback).
    """
    if filepath is None:
        primary_path = os.path.join(PROJECT_ROOT, "data", "reviews.csv")
        fallback_path = os.path.join(PROJECT_ROOT, "data", "IMDB Dataset.csv")
        if os.path.exists(primary_path):
            filepath = primary_path
        elif os.path.exists(fallback_path):
            filepath = fallback_path
        else:
            raise FileNotFoundError(
                f"Dataset not found at {primary_path} or {fallback_path}.\n"
                "Please download the 'IMDB Dataset of 50K Movie Reviews' from Kaggle:\n"
                "https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews\n"
                "and save it as 'data/reviews.csv'."
            )

    print(f"[1/7] Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)

    # Standardize column names
    df.columns = [c.strip().lower() for c in df.columns]
    if 'review' not in df.columns or 'sentiment' not in df.columns:
        raise ValueError("Dataset must contain 'review' and 'sentiment' columns.")

    print(f"      Loaded {len(df):,} reviews.")
    print(f"      Sentiment distribution:\n{df['sentiment'].value_counts().to_string()}")
    return df


def preprocess_reviews(df):
    """
    Applies text cleaning to all reviews with progress logging.
    """
    print("\n[2/7] Preprocessing review texts (cleaning HTML, URLs, stopwords, lemmatizing)...")
    start_time = time.time()
    
    # Process text
    df['cleaned_review'] = df['review'].apply(clean_text)
    
    elapsed = time.time() - start_time
    print(f"      Preprocessing completed in {elapsed:.1f} seconds.")
    return df


def split_data(df):
    """
    Splits data into stratified 80% train and 20% test sets.
    """
    print("\n[3/7] Performing 80/20 Stratified Train-Test Split (random_state=42)...")
    X = df['cleaned_review']
    y = df['sentiment']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"      Training samples  : {len(X_train):,}")
    print(f"      Testing samples   : {len(X_test):,}")
    return X_train, X_test, y_train, y_test


def vectorize_text(X_train, X_test):
    """
    Extracts features using TfidfVectorizer.
    Fitted ONLY on training data to prevent data leakage.
    """
    print("\n[4/7] Fitting TfidfVectorizer (ngram_range=(1, 2), max_features=50,000)...")
    start_time = time.time()
    
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        sublinear_tf=True
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    elapsed = time.time() - start_time
    print(f"      Feature matrix shape (Train): {X_train_vec.shape}")
    print(f"      Feature matrix shape (Test) : {X_test_vec.shape}")
    print(f"      TF-IDF vectorization completed in {elapsed:.1f} seconds.")
    return vectorizer, X_train_vec, X_test_vec


def plot_and_save_confusion_matrix(cm, model_name, filename, classes=['negative', 'positive']):
    """
    Plots and saves a high-quality annotated confusion matrix heatmap.
    """
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=classes,
        yticklabels=classes,
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"}
    )
    plt.title(f"Confusion Matrix: {model_name}", fontsize=13, pad=12, weight='bold')
    plt.xlabel("Predicted Sentiment", fontsize=11)
    plt.ylabel("Actual Sentiment", fontsize=11)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


def train_and_evaluate(models, X_train_vec, X_test_vec, y_train, y_test, reports_dir):
    """
    Trains each classifier, records evaluation metrics, and saves confusion matrix plots.
    """
    print("\n[5/7] Training and evaluating classical machine learning models...")
    os.makedirs(reports_dir, exist_ok=True)
    
    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"\n      --> Training {name}...")
        t0 = time.time()
        model.fit(X_train_vec, y_train)
        train_time = time.time() - t0

        t1 = time.time()
        y_pred = model.predict(X_test_vec)
        eval_time = time.time() - t1

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label='positive')
        rec = recall_score(y_test, y_pred, pos_label='positive')
        f1 = f1_score(y_test, y_pred, pos_label='positive')
        cm = confusion_matrix(y_test, y_pred, labels=['negative', 'positive'])

        print(f"          Accuracy : {acc:.4f} ({acc*100:.2f}%)")
        print(f"          Precision: {prec:.4f}")
        print(f"          Recall   : {rec:.4f}")
        print(f"          F1-Score : {f1:.4f}")
        print(f"          Train Time: {train_time:.2f}s | Eval Time: {eval_time:.2f}s")

        # Save confusion matrix plot
        safe_name = name.lower().replace(" ", "_")
        cm_path = os.path.join(reports_dir, f"cm_{safe_name}.png")
        plot_and_save_confusion_matrix(cm, name, cm_path)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
            "Train_Time_sec": round(train_time, 2)
        })
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    
    # Save comparison table
    comparison_csv_path = os.path.join(reports_dir, "model_comparison.csv")
    results_df.to_csv(comparison_csv_path, index=False)
    print(f"\n[6/7] Saved model comparison metrics to: {comparison_csv_path}")

    # Plot comparison bar chart
    plt.figure(figsize=(9, 5))
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1_Score"]
    plot_df = results_df.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metric", value_name="Score")
    
    ax = sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette="viridis")
    plt.title("Model Performance Comparison (IMDB 50K)", fontsize=13, weight="bold", pad=12)
    plt.ylim(0.75, 1.0)
    plt.ylabel("Score (0.0 to 1.0)", fontsize=11)
    plt.xlabel("Evaluation Metric", fontsize=11)
    plt.legend(loc="lower right")
    
    for p in ax.patches:
        val = p.get_height()
        if val > 0:
            ax.annotate(f"{val:.3f}", (p.get_x() + p.get_width() / 2., val),
                        ha='center', va='bottom', fontsize=8, xytext=(0, 2),
                        textcoords='offset points')
                        
    plt.tight_layout()
    chart_path = os.path.join(reports_dir, "model_comparison_chart.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"      Saved comparison chart to: {chart_path}")

    return results_df, trained_models


def save_best_model(results_df, trained_models, vectorizer, models_dir):
    """
    Selects the best performing model by F1-Score and saves artifacts with joblib.
    """
    print("\n[7/7] Selecting and saving best model...")
    os.makedirs(models_dir, exist_ok=True)

    best_row = results_df.sort_values(by="F1_Score", ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_model = trained_models[best_model_name]

    print(f"      Best Model: {best_model_name} (F1-Score: {best_row['F1_Score']:.4f})")

    model_path = os.path.join(models_dir, "best_model.joblib")
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.joblib")
    info_path = os.path.join(models_dir, "model_info.json")

    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    model_info = {
        "best_model_name": best_model_name,
        "metrics": best_row.to_dict(),
        "ngram_range": [1, 2],
        "max_features": 50000,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(info_path, "w") as f:
        json.dump(model_info, f, indent=4)

    print(f"      Saved best model to        : {model_path}")
    print(f"      Saved TF-IDF vectorizer to : {vectorizer_path}")
    print(f"      Saved model info to        : {info_path}")


def main():
    print("=" * 70)
    print("  SENTIMENT ANALYSER - CLASSICAL MACHINE LEARNING PIPELINE")
    print("=" * 70)

    reports_dir = os.path.join(PROJECT_ROOT, "reports")
    models_dir = os.path.join(PROJECT_ROOT, "models")

    # Step 1: Load dataset
    df = load_dataset()

    # Step 2: Preprocess reviews
    df = preprocess_reviews(df)

    # Step 3: Train-Test Split (80/20 Stratified)
    X_train, X_test, y_train, y_test = split_data(df)

    # Step 4: TF-IDF Vectorization
    vectorizer, X_train_vec, X_test_vec = vectorize_text(X_train, X_test)

    # Step 5: Define Classical ML Models
    # LinearSVC handles large sparse TF-IDF matrices exceptionally well
    # LogisticRegression is robust, fast, and naturally outputs probabilities
    # MultinomialNB is the classic probabilistic NLP baseline
    models = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=1.0),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Linear SVM": LinearSVC(random_state=42, max_iter=2000, dual='auto')
    }

    # Step 6: Train & Evaluate
    results_df, trained_models = train_and_evaluate(
        models, X_train_vec, X_test_vec, y_train, y_test, reports_dir
    )

    # Step 7: Save Best Model
    save_best_model(results_df, trained_models, vectorizer, models_dir)

    print("\n" + "=" * 70)
    print("  TRAINING PIPELINE FINISHED SUCCESSFULLY!")
    print("=" * 70)
    print("\nFinal Comparison Summary:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
