"""
Production-Grade Sentiment Analysis Web Dashboard.

College Minor Project: Classical Machine Learning Sentiment Analyser
Enhanced with:
- 3-Class Sentiment Output (Positive, Neutral, Negative)
- Interactive Plotly Visualizations (Gauge, Donut, Timeline, Aspect Polarity)
- Aspect-Based Sentiment Analysis (ABSA) for Movies & Tech Products
- Hinglish (Hindi-English code-mixed) Normalization & Detection
- Live Social Media Stream Analysis (YouTube, Reddit, Web Reviews)
- Batch CSV Upload with Bulk Analytics & Export
"""

import os
import sys
import io
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocess import clean_text
from src.predict import predict_sentiment, predict_sentiment_details
from src.hinglish import detect_hinglish, normalize_hinglish
from src.aspect import extract_aspect_sentiment
from src.live_data import get_social_stream, fetch_live_web_feed

# Configure Streamlit page
st.set_page_config(
    page_title="Sentimix | Classical ML Sentiment Intelligence",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Glassmorphic Aesthetics)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .hero-banner {
        background: radial-gradient(circle at top left, #1e1b4b 0%, #0f172a 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 2rem 2.2rem;
        border-radius: 18px;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-right: 8px;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
    .badge-primary { background: rgba(99, 102, 241, 0.2); color: #a5b4fc; }
    .badge-success { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; }
    .badge-warning { background: rgba(245, 158, 11, 0.2); color: #fcd34d; }
    .badge-danger  { background: rgba(239, 68, 68, 0.2); color: #fca5a5; }
    
    .card-pos {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.05) 100%);
        border: 1.5px solid #10b981;
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
    }
    .card-neg {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(220, 38, 38, 0.05) 100%);
        border: 1.5px solid #ef4444;
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
    }
    .card-neu {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.15) 0%, rgba(217, 119, 6, 0.05) 100%);
        border: 1.5px solid #f59e0b;
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
    }
    
    .metric-box {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 8px 16px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


def load_model_comparison():
    comp_path = os.path.join(PROJECT_ROOT, "reports", "model_comparison.csv")
    if os.path.exists(comp_path):
        return pd.read_csv(comp_path)
    return None


def create_gauge_chart(prob_pos: float, label: str):
    """Generates an interactive Plotly Gauge meter."""
    val = round(prob_pos * 100, 1)
    
    if label == "Positive":
        bar_color = "#10b981"
    elif label == "Negative":
        bar_color = "#ef4444"
    else:
        bar_color = "#f59e0b"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Sentiment Polarity ({label})", 'font': {'size': 16, 'color': '#e2e8f0'}},
        number={'suffix': "%", 'font': {'size': 26, 'color': '#ffffff'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
            'bar': {'color': bar_color, 'thickness': 0.3},
            'bgcolor': "rgba(255, 255, 255, 0.05)",
            'borderwidth': 1,
            'bordercolor': "#334155",
            'steps': [
                {'range': [0, 46], 'color': "rgba(239, 68, 68, 0.25)"},
                {'range': [46, 54], 'color': "rgba(245, 158, 11, 0.25)"},
                {'range': [54, 100], 'color': "rgba(16, 185, 129, 0.25)"}
            ]
        }
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={'color': "#e2e8f0"}
    )
    return fig


def main():
    # ==========================
    # SIDEBAR CONFIGURATION
    # ==========================
    with st.sidebar:
        st.markdown("### 🎓 Minor Project Hub")
        st.markdown("**Domain:** Natural Language Processing")
        st.markdown("**Algorithms:** Classical ML (No Transformers)")
        st.markdown("**Dataset:** IMDB 50K Movie Reviews")
        st.markdown("---")

        st.subheader("⚙️ Analysis Settings")
        three_class = st.toggle("Enable 3-Class Mode (Pos / Neu / Neg)", value=True,
                                help="Classifies borderline or ambiguous reviews as Neutral.")
        
        neutral_threshold = 0.54
        if three_class:
            neutral_threshold = st.slider(
                "Neutral Zone Sensitivity",
                min_value=0.51, max_value=0.60, value=0.54, step=0.01,
                help="Higher values create a wider neutral boundary."
            )

        st.markdown("---")
        st.subheader("📊 Benchmark Summary")
        comp_df = load_model_comparison()
        if comp_df is not None:
            st.dataframe(
                comp_df.style.highlight_max(
                    subset=["Accuracy", "Precision", "Recall", "F1_Score"],
                    color="#1e3a5f"
                ),
                use_container_width=True,
                hide_index=True
            )
            st.caption("🏆 **Linear SVM** achieved highest test F1-Score (0.9113).")
        else:
            st.warning("No benchmark found. Run `python src/train.py`.")

        st.markdown("---")
        st.caption("Developed with Scikit-Learn, NLTK, Plotly & Streamlit.")

    # ==========================
    # HEADER BANNER
    # ==========================
    st.markdown("""
    <div class="hero-banner">
        <span class="badge badge-primary">Classical Machine Learning</span>
        <span class="badge badge-success">3-Class Sentiment</span>
        <span class="badge badge-warning">Aspect-Based ABSA</span>
        <span class="badge badge-primary">Hinglish Code-Mixed</span>
        <span class="badge badge-danger">Live Social Stream</span>
        <h1 style="color: #ffffff; margin: 0.9rem 0 0.3rem 0; font-size: 2.3rem; font-weight: 800;">
            🎬 Sentimix Intelligence Suite
        </h1>
        <p style="color: #94a3b8; margin: 0; font-size: 1.05rem;">
            Advanced NLP sentiment analysis powered by 50k TF-IDF bi-grams, negation preservation, and Linear SVM.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Multi-tab layout
    tab_single, tab_aspect, tab_live, tab_batch, tab_viva = st.tabs([
        "🎯 Live Sentence Analyser",
        "🔍 Aspect-Based Sentiment (ABSA)",
        "🌐 Live Social Streams",
        "📂 Batch CSV Analytics",
        "🎓 Viva & Benchmarks"
    ])

    # =========================================================
    # TAB 1: LIVE SENTENCE ANALYSER
    # =========================================================
    with tab_single:
        st.markdown("##### 💡 Try quick review presets:")

        sample_presets = [
            ("Masterpiece", "An absolute masterpiece with brilliant acting, sharp direction, and breathtaking visuals!"),
            ("Terrible Flop", "Terrible waste of time. The acting was awful and the plot made no sense."),
            ("Tricky Negation", "The movie was not bad at all, actually quite entertaining!"),
            ("Hinglish Negation", "Bhai movie bilkul bakwas thi, total time waste aur ghatiya acting!"),
            ("Hinglish Praise", "Acting bahut mast thi, story bhi zabardast aur paisa wasool film hai!"),
            ("Ambiguous Neutral", "The film was okay, decent visuals but the story was average.")
        ]

        preset_cols = st.columns(len(sample_presets))
        if "sentence_input" not in st.session_state:
            st.session_state["sentence_input"] = sample_presets[0][1]

        for idx, (label, text_val) in enumerate(sample_presets):
            if preset_cols[idx].button(label, key=f"btn_p_{idx}", use_container_width=True):
                st.session_state["sentence_input"] = text_val

        user_review = st.text_area(
            "Enter review text (English or Hinglish):",
            value=st.session_state["sentence_input"],
            height=120
        )

        col_an, _ = st.columns([1, 4])
        with col_an:
            analyse_pressed = st.button("🚀 Analyse Sentiment", type="primary", use_container_width=True)

        if user_review.strip():
            res = predict_sentiment_details(
                user_review,
                three_class=three_class,
                neutral_threshold=neutral_threshold
            )

            res_col1, res_col2 = st.columns([1.2, 1.8])

            with res_col1:
                lbl = res["label"]
                conf_pct = res["confidence"] * 100

                if lbl == "Positive":
                    st.markdown(f"""
                    <div class="card-pos">
                        <h2 style="color: #10b981; margin: 0;">👍 POSITIVE</h2>
                        <p style="color: #cbd5e1; margin: 0.5rem 0 0 0; font-size: 1.1rem;">
                            Confidence: <strong>{conf_pct:.1f}%</strong>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                elif lbl == "Negative":
                    st.markdown(f"""
                    <div class="card-neg">
                        <h2 style="color: #ef4444; margin: 0;">👎 NEGATIVE</h2>
                        <p style="color: #cbd5e1; margin: 0.5rem 0 0 0; font-size: 1.1rem;">
                            Confidence: <strong>{conf_pct:.1f}%</strong>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="card-neu">
                        <h2 style="color: #f59e0b; margin: 0;">⚖️ NEUTRAL / MIXED</h2>
                        <p style="color: #cbd5e1; margin: 0.5rem 0 0 0; font-size: 1.1rem;">
                            Confidence: <strong>{conf_pct:.1f}%</strong> (Borderline)
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                if res["is_hinglish"]:
                    st.markdown("""
                    <div style="margin-top: 1rem;">
                        <span class="badge badge-warning">Hinglish Code-Mixed Detected</span>
                    </div>
                    """, unsafe_allow_html=True)

            with res_col2:
                gauge = create_gauge_chart(res["prob_positive"], res["label"])
                st.plotly_chart(gauge, use_container_width=True)

            # Viva Pipeline Inspection Expander
            with st.expander("🔬 View NLP Pipeline Transformations (Viva Inspection)", expanded=True):
                p1, p2, p3 = st.columns(3)
                with p1:
                    st.markdown("**1. Raw Input:**")
                    st.info(user_review)
                with p2:
                    st.markdown("**2. Hinglish Normalization:**")
                    if res["is_hinglish"]:
                        st.code(res["normalized_text"], language="text")
                    else:
                        st.write("*(No Hinglish tokens detected)*")
                with p3:
                    st.markdown("**3. Cleaned Tokens (Negations Preserved):**")
                    st.code(res["cleaned_text"], language="text")

                st.caption("Negation words (`not`, `never`, `no`) were preserved to prevent semantic inversion in n-gram feature mapping.")

    # =========================================================
    # TAB 2: ASPECT-BASED SENTIMENT ANALYSIS (ABSA)
    # =========================================================
    with tab_aspect:
        st.subheader("🔍 Aspect-Based Sentiment Analysis")
        st.markdown(
            "Instead of a monolithic label, ABSA breaks down the review into **individual facets** (e.g. Acting vs Plot, or Battery vs Camera)."
        )

        domain_col, preset_aspect_col = st.columns([1, 2])
        with domain_col:
            selected_domain = st.selectbox(
                "Select Domain:",
                options=["movie", "tech_product"],
                format_func=lambda x: "🎬 Movie Reviews" if x == "movie" else "📱 Tech & Product Reviews"
            )

        aspect_samples = {
            "movie": "The acting was phenomenal and cinematography was breathtaking, but the plot was terrible and pacing was so slow.",
            "tech_product": "The camera quality is extraordinary and display is super smooth, but battery life is awful and charging is sluggish."
        }

        aspect_input = st.text_area(
            "Enter multi-aspect review:",
            value=aspect_samples[selected_domain],
            height=100
        )

        if st.button("📊 Extract Aspect Sentiments", type="primary"):
            aspect_results = extract_aspect_sentiment(
                aspect_input,
                domain=selected_domain,
                predict_fn=lambda txt: predict_sentiment(txt, three_class=three_class, neutral_threshold=neutral_threshold)
            )

            if not aspect_results:
                st.warning("No known domain aspects were detected in this text. Try mentioning acting, plot, direction, battery, camera, etc.")
            else:
                a_col1, a_col2 = st.columns([1.5, 1])

                with a_col1:
                    st.markdown("#### Aspect Breakdown")
                    for asp in aspect_results:
                        asp_lbl = asp["sentiment"]
                        conf_val = asp["confidence"] * 100
                        tag_color = "#10b981" if asp_lbl == "Positive" else ("#ef4444" if asp_lbl == "Negative" else "#f59e0b")
                        
                        st.markdown(f"""
                        <div style="background: rgba(255, 255, 255, 0.04); border-left: 4px solid {tag_color}; padding: 10px 14px; border-radius: 6px; margin-bottom: 10px;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <strong style="font-size: 1.05rem;">{asp['aspect']}</strong>
                                <span style="color: {tag_color}; font-weight: 700;">{asp_lbl.upper()} ({conf_val:.1f}%)</span>
                            </div>
                            <div style="font-size: 0.9rem; color: #94a3b8; margin-top: 4px;">
                                Context: "<em>{asp['context']}</em>"
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                with a_col2:
                    st.markdown("#### Polarity Overview")
                    aspect_df = pd.DataFrame(aspect_results)
                    aspect_df["score"] = aspect_df.apply(
                        lambda r: r["confidence"] if r["sentiment"] == "Positive" else (-r["confidence"] if r["sentiment"] == "Negative" else 0.0),
                        axis=1
                    )
                    
                    fig_bar = px.bar(
                        aspect_df,
                        x="score",
                        y="aspect",
                        orientation="h",
                        color="sentiment",
                        color_discrete_map={"Positive": "#10b981", "Negative": "#ef4444", "Neutral": "#f59e0b"},
                        range_x=[-1.0, 1.0],
                        labels={"score": "Sentiment Polarity (-1 to +1)", "aspect": "Aspect"}
                    )
                    fig_bar.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font={"color": "#e2e8f0"},
                        height=280,
                        margin=dict(l=10, r=10, t=10, b=10)
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

    # =========================================================
    # TAB 3: LIVE SOCIAL MEDIA STREAMS
    # =========================================================
    with tab_live:
        st.subheader("🌐 Real-Time Social Media Sentiment Stream")
        st.markdown(
            "Analyze public sentiment from **YouTube comments, Reddit discussions, and live web reviews** in real time."
        )

        t_col1, t_col2, t_col3 = st.columns([1.5, 1, 1])
        with t_col1:
            stream_topic = st.selectbox(
                "Select Trending Stream:",
                options=["Dune: Part Two", "Oppenheimer", "Tech Review: iPhone 16 Pro"]
            )
        with t_col2:
            live_source = st.radio("Stream Source:", ["Curated Social Stream", "Live Google News Reviews"], horizontal=True)

        use_online = (live_source == "Live Google News Reviews")
        social_df = get_social_stream(stream_topic, fetch_online=use_online)

        if not social_df.empty:
            # Predict sentiments for stream
            preds = [
                predict_sentiment_details(t, three_class=three_class, neutral_threshold=neutral_threshold)
                for t in social_df["text"]
            ]
            social_df["sentiment"] = [p["label"] for p in preds]
            social_df["confidence"] = [p["confidence"] for p in preds]
            social_df["polarity"] = [p["polarity"] for p in preds]

            # Summary Metrics Row
            total_posts = len(social_df)
            pos_count = (social_df["sentiment"] == "Positive").sum()
            neg_count = (social_df["sentiment"] == "Negative").sum()
            neu_count = (social_df["sentiment"] == "Neutral").sum()
            
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Comments Analysed", total_posts)
            m2.metric("Positive Sentiment", f"{pos_count} ({pos_count/total_posts*100:.1f}%)")
            m3.metric("Negative Sentiment", f"{neg_count} ({neg_count/total_posts*100:.1f}%)")
            m4.metric("Neutral / Mixed", f"{neu_count} ({neu_count/total_posts*100:.1f}%)")

            chart_c1, chart_c2 = st.columns(2)
            with chart_c1:
                # Donut Chart
                counts_df = social_df["sentiment"].value_counts().reset_index()
                counts_df.columns = ["Sentiment", "Count"]
                fig_donut = px.pie(
                    counts_df,
                    names="Sentiment",
                    values="Count",
                    hole=0.55,
                    color="Sentiment",
                    color_discrete_map={"Positive": "#10b981", "Negative": "#ef4444", "Neutral": "#f59e0b"},
                    title="Sentiment Distribution"
                )
                fig_donut.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e2e8f0"})
                st.plotly_chart(fig_donut, use_container_width=True)

            with chart_c2:
                # Polarity Timeline Chart
                social_df["Index"] = range(1, len(social_df) + 1)
                fig_trend = px.line(
                    social_df,
                    x="Index",
                    y="polarity",
                    markers=True,
                    title="Sentiment Polarity Trajectory (-1.0 to +1.0)",
                    labels={"polarity": "Polarity", "Index": "Post Order"}
                )
                fig_trend.add_hline(y=0.0, line_dash="dash", line_color="#94a3b8")
                fig_trend.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "#e2e8f0"},
                    yaxis_range=[-1.05, 1.05]
                )
                st.plotly_chart(fig_trend, use_container_width=True)

            # Feed List
            st.markdown("#### Live Discussion Feed")
            for _, row in social_df.iterrows():
                badge_class = "badge-success" if row["sentiment"] == "Positive" else ("badge-danger" if row["sentiment"] == "Negative" else "badge-warning")
                st.markdown(f"""
                <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08); padding: 12px 16px; border-radius: 10px; margin-bottom: 8px;">
                    <div style="display: flex; justify-content: space-between;">
                        <span style="font-weight: 700; color: #a5b4fc;">{row['source']} • @{row['author']}</span>
                        <span class="badge {badge_class}">{row['sentiment']} ({row['confidence']*100:.1f}%)</span>
                    </div>
                    <div style="margin-top: 6px; font-size: 0.95rem; color: #cbd5e1;">
                        "{row['text']}"
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No stream data retrieved. Select a topic above.")

    # =========================================================
    # TAB 4: BATCH CSV UPLOAD & ANALYTICS
    # =========================================================
    with tab_batch:
        st.subheader("📂 Batch Review CSV Processing")
        st.markdown("Upload any CSV containing reviews (e.g. `review` or `text` column) to analyze hundreds of entries simultaneously.")

        uploaded_file = st.file_uploader("Upload CSV file:", type=["csv"])

        use_demo_batch = st.checkbox("Or load a sample batch of 25 IMDB reviews", value=True)

        batch_df = None
        if uploaded_file is not None:
            batch_df = pd.read_csv(uploaded_file)
        elif use_demo_batch:
            # Sample 25 rows from data/reviews.csv
            reviews_csv = os.path.join(PROJECT_ROOT, "data", "reviews.csv")
            if os.path.exists(reviews_csv):
                batch_df = pd.read_csv(reviews_csv).sample(n=25, random_state=42).copy()

        if batch_df is not None:
            text_col = "review" if "review" in batch_df.columns else ("text" if "text" in batch_df.columns else batch_df.columns[0])
            st.write(f"Using column: **`{text_col}`** ({len(batch_df)} rows)")

            if st.button("⚡ Run Bulk Sentiment Prediction", type="primary"):
                with st.spinner("Processing reviews with TF-IDF and Linear SVM..."):
                    preds = [
                        predict_sentiment_details(str(t), three_class=three_class, neutral_threshold=neutral_threshold)
                        for t in batch_df[text_col]
                    ]
                    batch_df["Predicted_Sentiment"] = [p["label"] for p in preds]
                    batch_df["Confidence"] = [p["confidence"] for p in preds]
                    batch_df["Is_Hinglish"] = [p["is_hinglish"] for p in preds]

                # Metric cards
                tot = len(batch_df)
                p_c = (batch_df["Predicted_Sentiment"] == "Positive").sum()
                n_c = (batch_df["Predicted_Sentiment"] == "Negative").sum()
                u_c = (batch_df["Predicted_Sentiment"] == "Neutral").sum()
                avg_conf = batch_df["Confidence"].mean() * 100

                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Total Reviews", tot)
                b2.metric("Positive Share", f"{p_c} ({p_c/tot*100:.1f}%)")
                b3.metric("Negative Share", f"{n_c} ({n_c/tot*100:.1f}%)")
                b4.metric("Avg Model Confidence", f"{avg_conf:.1f}%")

                # Distribution Chart
                b_chart = px.histogram(
                    batch_df,
                    x="Predicted_Sentiment",
                    color="Predicted_Sentiment",
                    color_discrete_map={"Positive": "#10b981", "Negative": "#ef4444", "Neutral": "#f59e0b"},
                    title="Batch Sentiment Distribution"
                )
                b_chart.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#e2e8f0"})
                st.plotly_chart(b_chart, use_container_width=True)

                # Show annotated table
                st.dataframe(batch_df[[text_col, "Predicted_Sentiment", "Confidence", "Is_Hinglish"]].head(15), use_container_width=True)

                # Export CSV button
                csv_buffer = io.StringIO()
                batch_df.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="📥 Download Annotated CSV",
                    data=csv_buffer.getvalue(),
                    file_name="sentimix_batch_predictions.csv",
                    mime="text/csv"
                )

    # =========================================================
    # TAB 5: VIVA & MODEL BENCHMARKS
    # =========================================================
    with tab_viva:
        st.subheader("🎓 College Viva Defense & Benchmarks")
        st.markdown("Explanatory questions, architecture decisions, and theoretical principles for your presentation.")

        v1, v2 = st.columns(2)
        with v1:
            st.markdown("#### 🏆 Benchmark Matrix")
            if comp_df is not None:
                st.dataframe(comp_df, use_container_width=True, hide_index=True)
            
            st.markdown("#### 🖼️ Confusion Matrix Viewer")
            cm_files = {
                "Linear SVM (Best Model)": "cm_linear_svm.png",
                "Logistic Regression": "cm_logistic_regression.png",
                "Multinomial Naive Bayes": "cm_multinomial_naive_bayes.png"
            }
            cm_sel = st.selectbox("Select Model:", list(cm_files.keys()))
            cm_img_path = os.path.join(PROJECT_ROOT, "reports", cm_files[cm_sel])
            if os.path.exists(cm_img_path):
                st.image(cm_img_path, caption=f"Confusion Matrix: {cm_sel}", use_container_width=True)

        with v2:
            st.markdown("#### 💬 Top Viva Questions & Answers")
            
            with st.expander("1. Why use Classical ML instead of Transformers (BERT)?", expanded=True):
                st.write(
                    "Classical ML with TF-IDF provides **91.1% accuracy** while running in **0.88 seconds** on a standard CPU with zero GPU requirements and minimal memory footprint. In production, this allows processing tens of thousands of reviews per second."
                )

            with st.expander("2. Why is negation preservation critical in stopword removal?"):
                st.write(
                    "Standard NLTK stopword lists remove `'not'`, turning *'not good'* into *'good'*, causing disastrous false-positive misclassifications. We explicitly protected negations and paired them with bi-gram TF-IDF so phrases like *'not good'* form distinct features."
                )

            with st.expander("3. How do you extract confidence from a Linear SVM?"):
                st.write(
                    "Unlike Logistic Regression, `LinearSVC` does not have a native `predict_proba`. We extract the geometric signed margin distance via `decision_function()` and pass it through a **Platt-scaling logistic sigmoid transformation** $P(y=1) = \\frac{1}{1 + e^{-f(x)}}$."
                )

            with st.expander("4. How does Hinglish sentiment detection work without retraining?"):
                st.write(
                    "Our architecture uses an intelligent lexical transliteration and normalization layer that maps colloquial Hinglish markers (e.g., *bakwas*, *mast*, *paisa wasool*) to standardized polar tokens before TF-IDF vectorization, preserving semantic intent within the 50k vocabulary."
                )


if __name__ == "__main__":
    main()
