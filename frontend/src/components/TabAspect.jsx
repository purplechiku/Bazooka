import React, { useState } from 'react';
import { analyzeAspects } from '../api';

const ASPECT_SAMPLES = {
  movie: 'The acting was phenomenal and cinematography was breathtaking, but the plot was terrible and pacing was so slow.',
  tech_product: 'The camera quality is extraordinary and display is super smooth, but battery life is awful and charging is sluggish.',
};

function TabAspect({ settings }) {
  const [domain, setDomain] = useState('movie');
  const [text, setText] = useState(ASPECT_SAMPLES.movie);
  const [loading, setLoading] = useState(false);
  const [aspectData, setAspectData] = useState(null);
  const [error, setError] = useState(null);

  const handleDomainChange = (newDomain) => {
    setDomain(newDomain);
    setText(ASPECT_SAMPLES[newDomain]);
    setAspectData(null);
  };

  const handleExtract = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await analyzeAspects(text, domain, settings);
      setAspectData(res);
    } catch (err) {
      setError(err.message || 'Failed to extract aspect sentiments');
    } finally {
      setLoading(false);
    }
  };

  const getSentimentColor = (sentiment) => {
    if (sentiment === 'Positive') return 'var(--pos)';
    if (sentiment === 'Negative') return 'var(--neg)';
    return 'var(--neu)';
  };

  return (
    <div style={{ padding: '36px 0' }}>
      <div style={{ marginBottom: '28px' }}>
        <h2>Aspect-based sentiment analysis</h2>
        <p className="sub">
          Instead of assigning a single monolithic label, aspect extraction splits feedback into contextual clauses and scores individual facets independently.
        </p>
      </div>

      {/* Domain Selection Chips */}
      <div style={{ display: 'flex', gap: '8px', marginBottom: '20px' }}>
        <button
          type="button"
          className={`chip ${domain === 'movie' ? 'active' : ''}`}
          onClick={() => handleDomainChange('movie')}
        >
          Movie reviews domain
        </button>
        <button
          type="button"
          className={`chip ${domain === 'tech_product' ? 'active' : ''}`}
          onClick={() => handleDomainChange('tech_product')}
        >
          Technology & product domain
        </button>
      </div>

      {/* Input */}
      <div className="card" style={{ marginBottom: '24px' }}>
        <label className="tool-label" htmlFor="aspect-txt">Review text with multiple aspects</label>
        <textarea
          id="aspect-txt"
          className="tool-textarea"
          value={text}
          onChange={(e) => setText(e.target.value)}
          rows={3}
          style={{ minHeight: '120px' }}
        />
        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '14px' }}>
          <button
            type="button"
            className="btn"
            onClick={handleExtract}
            disabled={loading || !text.trim()}
          >
            {loading ? 'Dissecting clauses...' : 'Extract aspect scores'}
          </button>
        </div>
      </div>

      {error && (
        <div style={{ background: 'var(--neg-subtle)', border: '1px solid var(--neg)', padding: '14px', borderRadius: '4px', color: 'var(--neg)', marginBottom: '24px' }}>
          {error}
        </div>
      )}

      {/* Results Grid */}
      {aspectData && (
        <div>
          {aspectData.aspects.length === 0 ? (
            <div className="card" style={{ textAlign: 'center', padding: '36px', color: 'var(--muted)' }}>
              No domain-specific aspects detected in this text. Try mentioning acting, plot, camera, or battery.
            </div>
          ) : (
            <div className="mgrid">
              {/* Left: Clause breakdown */}
              <div className="card">
                <h2>Aspect breakdown ({aspectData.aspects.length})</h2>
                <p className="note">Identified facets and their contextual clauses.</p>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  {aspectData.aspects.map((asp, idx) => (
                    <div
                      key={idx}
                      style={{
                        padding: '14px',
                        border: '1px solid var(--line)',
                        borderLeft: `4px solid ${getSentimentColor(asp.sentiment)}`,
                        borderRadius: '4px',
                        background: 'var(--surface-solid)',
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <strong style={{ fontSize: '16px' }}>{asp.aspect}</strong>
                        <span
                          className={`tag ${asp.sentiment === 'Positive' ? 'p' : asp.sentiment === 'Negative' ? 'n' : 'neutral'}`}
                        >
                          {asp.sentiment} ({(asp.confidence * 100).toFixed(0)}%)
                        </span>
                      </div>
                      <div style={{ color: 'var(--muted)', fontSize: '14px', marginTop: '6px' }}>
                        Clause: "{asp.context}"
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Right: Polarity spectrum */}
              <div className="card">
                <h2>Polarity distribution</h2>
                <p className="note">Signed polarity from -1.0 (negative) to +1.0 (positive).</p>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                  {aspectData.aspects.map((asp, idx) => {
                    const color = getSentimentColor(asp.sentiment);
                    const leftPos = Math.min(50, ((asp.score + 1) / 2) * 100);
                    const widthPct = Math.abs(asp.score) * 50;

                    return (
                      <div key={idx}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px', marginBottom: '4px' }}>
                          <span style={{ fontWeight: '600' }}>{asp.aspect}</span>
                          <span style={{ fontFamily: 'var(--font-mono)', fontWeight: '700', color }}>
                            {asp.score > 0 ? `+${asp.score.toFixed(2)}` : asp.score.toFixed(2)}
                          </span>
                        </div>
                        <div style={{ height: '8px', background: 'var(--line)', borderRadius: '2px', position: 'relative', overflow: 'hidden' }}>
                          <div
                            style={{
                              position: 'absolute',
                              top: 0,
                              height: '100%',
                              left: `${leftPos}%`,
                              width: `${widthPct}%`,
                              backgroundColor: color,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default TabAspect;
