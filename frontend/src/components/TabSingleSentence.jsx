import React, { useState } from 'react';
import { analyzeSentence } from '../api';

const SAMPLE_PRESETS = [
  { label: 'Positive review', text: 'An absolute masterpiece with brilliant acting, sharp direction, and breathtaking visuals!' },
  { label: 'Negative review', text: 'Terrible waste of time. The acting was awful and the plot made no sense.' },
  { label: 'Neutral note', text: 'The film was okay, decent visuals but the story was average.' },
  { label: 'Tricky negation', text: 'The movie was not bad at all, actually quite entertaining!' },
  { label: 'Hinglish criticism', text: 'Bhai movie bilkul bakwas thi, total time waste aur ghatiya acting!' },
  { label: 'Hinglish praise', text: 'Acting bahut mast thi, story bhi zabardast aur paisa wasool film hai!' },
];

function TabSingleSentence({ settings }) {
  const [text, setText] = useState(SAMPLE_PRESETS[0].text);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const getWordCount = (str) => {
    return (str.trim().match(/\S+/g) || []).length;
  };

  const handleAnalyze = async (textToRun = text) => {
    if (!textToRun.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const data = await analyzeSentence(textToRun, settings);
      setResult(data);
    } catch (err) {
      setError(err.message || 'Error communicating with backend API');
    } finally {
      setLoading(false);
    }
  };

  const selectPreset = (sample) => {
    setText(sample.text);
    handleAnalyze(sample.text);
  };

  const handleClear = () => {
    setText('');
    setResult(null);
  };

  // Derive distribution bar widths
  let posPct = 0;
  let neuPct = 0;
  let negPct = 0;

  if (result) {
    if (result.label === 'Neutral') {
      neuPct = Math.round(result.confidence * 100);
      const remainder = 100 - neuPct;
      posPct = Math.round(remainder / 2);
      negPct = 100 - neuPct - posPct;
    } else {
      posPct = Math.round(result.prob_positive * 100);
      negPct = Math.round(result.prob_negative * 100);
      if (settings.threeClass) {
        neuPct = Math.max(0, 100 - posPct - negPct);
      }
    }
  }

  const getVerdictColor = () => {
    if (!result) return 'var(--ink)';
    if (result.label === 'Positive') return 'var(--pos)';
    if (result.label === 'Negative') return 'var(--neg)';
    return 'var(--neu)';
  };

  // Extract key terms for display
  const getKeyTerms = () => {
    if (!result) return [];
    const tokens = (result.cleaned_text || '').split(/\s+/).filter((t) => t.length > 2);
    return Array.from(new Set(tokens)).slice(0, 8);
  };

  return (
    <div>
      {/* Hero Intro */}
      <div className="hero">
        <h1>Find out how your text feels to read.</h1>
        <p className="lead">
          Paste a review, message, or feedback. Bazooka classifies it as positive, neutral, or negative and isolates the exact tokens driving the prediction.
        </p>

        {/* Split Analyser Tool */}
        <div className="tool">
          {/* Left: Input */}
          <div className="tool-input">
            <label className="tool-label" htmlFor="txt">Text to analyse</label>
            <textarea
              id="txt"
              className="tool-textarea"
              placeholder="Paste or type text here"
              value={text}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') handleAnalyze();
              }}
            />

            <div className="samples-row" aria-label="Sample texts">
              {SAMPLE_PRESETS.map((sample, idx) => (
                <button
                  key={idx}
                  type="button"
                  className="chip"
                  onClick={() => selectPreset(sample)}
                  disabled={loading}
                >
                  {sample.label}
                </button>
              ))}
            </div>

            <div className="tool-row">
              <button
                type="button"
                className="btn"
                onClick={() => handleAnalyze()}
                disabled={loading || !text.trim()}
              >
                {loading ? 'Analysing...' : 'Analyse text'}
              </button>
              <button
                type="button"
                className="btn ghost"
                onClick={handleClear}
                disabled={loading || !text}
              >
                Clear
              </button>
              <span className="word-count">{getWordCount(text)} words</span>
            </div>
          </div>

          {/* Right: Results */}
          <div className="tool-result">
            <div className="verdict">
              <small>Overall sentiment</small>
              <strong style={{ color: getVerdictColor() }}>
                {result ? result.label : 'No result yet'}
              </strong>
              <span className="conf">
                {result
                  ? `${(result.confidence * 100).toFixed(1)}% confidence • Polarity: ${result.polarity > 0 ? `+${result.polarity.toFixed(2)}` : result.polarity.toFixed(2)}`
                  : 'Add text and select Analyse text.'}
              </span>
            </div>

            {/* 3-Class Sentiment Bar */}
            <div className="sentiment-bar" role="img" aria-label="Sentiment distribution">
              <span className="b-pos" style={{ width: `${posPct}%` }} title={`Positive: ${posPct}%`} />
              <span className="b-neu" style={{ width: `${neuPct}%` }} title={`Neutral: ${neuPct}%`} />
              <span className="b-neg" style={{ width: `${negPct}%` }} title={`Negative: ${negPct}%`} />
            </div>

            {/* Legend */}
            <ul className="legend">
              <li>
                <span className="sw b-pos" />
                Positive
                <span className="n">{posPct}%</span>
              </li>
              <li>
                <span className="sw b-neu" />
                Neutral
                <span className="n">{neuPct}%</span>
              </li>
              <li>
                <span className="sw b-neg" />
                Negative
                <span className="n">{negPct}%</span>
              </li>
            </ul>

            {/* Contributing Tokens */}
            <div className="terms">
              <h3>Words that shaped the score</h3>
              <div className="terms-list">
                {result ? (
                  <>
                    {result.is_hinglish && (
                      <span className="tag hinglish">Hinglish code-mixed</span>
                    )}
                    {getKeyTerms().map((term, i) => (
                      <span
                        key={i}
                        className={`tag ${result.label === 'Positive' ? 'p' : result.label === 'Negative' ? 'n' : 'neutral'}`}
                      >
                        {term}
                      </span>
                    ))}
                  </>
                ) : (
                  <span className="empty-text">Key words will appear here.</span>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {error && (
        <div style={{ background: 'var(--neg-subtle)', border: '1px solid var(--neg)', padding: '14px', borderRadius: '4px', color: 'var(--neg)', marginBottom: '32px' }}>
          {error} — Verify the backend server is running via <code>python app.py</code>.
        </div>
      )}

      {/* Sequential NLP Pipeline Transformation Section */}
      {result && (
        <section className="block" style={{ paddingTop: '36px' }}>
          <h2>NLP pipeline transformation</h2>
          <p className="sub">
            Inspection of sequential token transformations from raw input through Hinglish normalization and negation preservation.
          </p>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '16px' }}>
            <div className="card">
              <h3>1. Raw input</h3>
              <p style={{ marginTop: '8px', color: 'var(--muted)', fontSize: '15px' }}>
                {text}
              </p>
            </div>
            <div className="card">
              <h3>2. Hinglish normalization</h3>
              <p style={{ marginTop: '8px', color: 'var(--muted)', fontSize: '15px' }}>
                {result.is_hinglish ? result.normalized_text : 'No code-mixed tokens detected (pass-through)'}
              </p>
            </div>
            <div className="card">
              <h3>3. Cleaned tokens</h3>
              <p style={{ marginTop: '8px', fontFamily: 'var(--font-mono)', fontSize: '14px', color: 'var(--ink)' }}>
                {result.cleaned_text || '(Empty tokens)'}
              </p>
            </div>
          </div>
        </section>
      )}

      {/* How it works */}
      <section className="block">
        <h2>How it works</h2>
        <p className="sub">Three steps from raw text to an explainable score you can act on.</p>
        <ol className="steps">
          <li>
            <h3>Submit text</h3>
            <p>Type a review, customer ticket, or paste code-mixed Hinglish phrases.</p>
          </li>
          <li>
            <h3>Score in context</h3>
            <p>50,000 bi-gram features protect negation context such as "not good" or "never recommend".</p>
          </li>
          <li>
            <h3>Review the verdict</h3>
            <p>See calibrated confidence, class distribution, and the exact terms that shaped the outcome.</p>
          </li>
        </ol>
      </section>
    </div>
  );
}

export default TabSingleSentence;
