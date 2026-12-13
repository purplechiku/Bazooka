import React, { useState, useEffect } from 'react';
import { fetchStreams } from '../api';

const TOPICS = [
  'Dune: Part Two',
  'Oppenheimer',
  'Tech Review: iPhone 16 Pro',
];

function TabStreams({ settings }) {
  const [topic, setTopic] = useState(TOPICS[0]);
  const [source, setSource] = useState('curated');
  const [loading, setLoading] = useState(false);
  const [streamData, setStreamData] = useState(null);
  const [error, setError] = useState(null);

  const loadStream = async (targetTopic = topic, targetSource = source) => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchStreams(targetTopic, targetSource, settings);
      setStreamData(data);
    } catch (err) {
      setError(err.message || 'Error fetching stream discussions');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadStream(topic, source);
  }, [topic, source, settings.threeClass, settings.neutralThreshold]);

  return (
    <div style={{ padding: '36px 0' }}>
      <div style={{ marginBottom: '28px' }}>
        <h2>Live social & discussion streams</h2>
        <p className="sub">
          Monitor public reactions across YouTube, Reddit, Twitter/X, and Google News RSS feeds to track sentiment shifts.
        </p>
      </div>

      {/* Filter Chips Bar */}
      <div className="card" style={{ padding: '16px 20px', marginBottom: '24px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '14px', fontWeight: '700', color: 'var(--muted)', textTransform: 'uppercase' }}>Topic:</span>
            {TOPICS.map((t, idx) => (
              <button
                key={idx}
                type="button"
                className={`chip ${topic === t ? 'active' : ''}`}
                onClick={() => setTopic(t)}
              >
                {t}
              </button>
            ))}
          </div>

          <div style={{ display: 'flex', gap: '8px' }}>
            <button
              type="button"
              className={`chip ${source === 'curated' ? 'active' : ''}`}
              onClick={() => setSource('curated')}
            >
              Curated social
            </button>
            <button
              type="button"
              className={`chip ${source === 'live' ? 'active' : ''}`}
              onClick={() => setSource('live')}
            >
              Live news feed
            </button>
            <button
              type="button"
              className="btn ghost sm"
              onClick={() => loadStream()}
              disabled={loading}
            >
              {loading ? 'Refreshing...' : 'Refresh'}
            </button>
          </div>
        </div>
      </div>

      {error && (
        <div style={{ background: 'var(--neg-subtle)', border: '1px solid var(--neg)', padding: '14px', borderRadius: '4px', color: 'var(--neg)', marginBottom: '24px' }}>
          {error}
        </div>
      )}

      {streamData && (
        <>
          {/* KPIs */}
          <div className="kpis">
            <div className="kpi">
              <b>{streamData.stats.total}</b>
              <span>Total posts analysed</span>
              <div className="meter"><i style={{ width: '100%' }} /></div>
            </div>
            <div className="kpi">
              <b style={{ color: 'var(--pos)' }}>{streamData.stats.positive_pct}%</b>
              <span>Positive sentiment ({streamData.stats.positive})</span>
              <div className="meter"><i style={{ width: `${streamData.stats.positive_pct}%`, background: 'var(--pos)' }} /></div>
            </div>
            <div className="kpi">
              <b style={{ color: 'var(--neu)' }}>{streamData.stats.neutral_pct}%</b>
              <span>Neutral / mixed ({streamData.stats.neutral})</span>
              <div className="meter"><i style={{ width: `${streamData.stats.neutral_pct}%`, background: 'var(--neu)' }} /></div>
            </div>
            <div className="kpi">
              <b style={{ color: 'var(--neg)' }}>{streamData.stats.negative_pct}%</b>
              <span>Negative sentiment ({streamData.stats.negative})</span>
              <div className="meter"><i style={{ width: `${streamData.stats.negative_pct}%`, background: 'var(--neg)' }} /></div>
            </div>
          </div>

          {/* Aggregate Sentiment Bar */}
          <div className="card" style={{ marginBottom: '24px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px', fontWeight: '700', marginBottom: '8px' }}>
              <span>Sentiment distribution</span>
              <span style={{ color: 'var(--muted)', fontWeight: '400' }}>{streamData.items.length} comments scored</span>
            </div>
            <div className="sentiment-bar">
              <span className="b-pos" style={{ width: `${streamData.stats.positive_pct}%` }} />
              <span className="b-neu" style={{ width: `${streamData.stats.neutral_pct}%` }} />
              <span className="b-neg" style={{ width: `${streamData.stats.negative_pct}%` }} />
            </div>
          </div>

          {/* Discussion Feed */}
          <div className="card">
            <h2>Discussion feed ({streamData.items.length})</h2>
            <p className="note">Individual posts scored with calibrated confidence.</p>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {streamData.items.map((item) => (
                <div
                  key={item.id}
                  style={{
                    padding: '14px',
                    border: '1px solid var(--line)',
                    borderRadius: '4px',
                    background: 'var(--surface-solid)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '6px' }}>
                    <span style={{ fontWeight: '700', fontSize: '14px' }}>
                      {item.source} • @{item.author}
                    </span>
                    <span className={`tag ${item.sentiment === 'Positive' ? 'p' : item.sentiment === 'Negative' ? 'n' : 'neutral'}`}>
                      {item.sentiment} ({(item.confidence * 100).toFixed(0)}%)
                    </span>
                  </div>
                  <p style={{ margin: 0, color: 'var(--ink)', fontSize: '15px' }}>
                    "{item.text}"
                  </p>
                </div>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export default TabStreams;
