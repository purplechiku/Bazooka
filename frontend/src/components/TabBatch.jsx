import React, { useState } from 'react';
import { runBatchAnalysis } from '../api';

function TabBatch({ settings }) {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [batchData, setBatchData] = useState(null);
  const [filterSentiment, setFilterSentiment] = useState('ALL');
  const [error, setError] = useState(null);

  const handleFileUpload = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
    }
  };

  const executeBatch = async (useDemo = false) => {
    setLoading(true);
    setError(null);
    try {
      const res = await runBatchAnalysis(useDemo ? null : file, useDemo, settings);
      setBatchData(res);
    } catch (err) {
      setError(err.message || 'Batch prediction failed');
    } finally {
      setLoading(false);
    }
  };

  const downloadCSV = () => {
    if (!batchData || !batchData.rows) return;
    const headers = ['ID', 'Review_Text', 'Predicted_Sentiment', 'Confidence', 'Polarity', 'Is_Hinglish'];
    const csvRows = [headers.join(',')];

    for (const r of batchData.rows) {
      const escapedText = `"${r.text.replace(/"/g, '""')}"`;
      csvRows.push([r.id, escapedText, r.sentiment, r.confidence, r.polarity, r.is_hinglish].join(','));
    }

    const blob = new Blob([csvRows.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', 'bazooka_batch_predictions.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const getFilteredRows = () => {
    if (!batchData || !batchData.rows) return [];
    if (filterSentiment === 'ALL') return batchData.rows;
    return batchData.rows.filter((r) => r.sentiment.toUpperCase() === filterSentiment);
  };

  const filteredRows = getFilteredRows();

  return (
    <div style={{ padding: '36px 0' }}>
      <div style={{ marginBottom: '28px' }}>
        <h2>Batch review CSV processing</h2>
        <p className="sub">
          Upload any CSV file containing customer feedback or load the reference 25 IMDB movie reviews to classify entries simultaneously.
        </p>
      </div>

      {/* Upload Zone Card */}
      <div className="card" style={{ padding: '32px', textAlign: 'center', marginBottom: '24px' }}>
        <h3 style={{ fontSize: '20px', marginBottom: '6px' }}>Select dataset source</h3>
        <p style={{ color: 'var(--muted)', fontSize: '15px', marginBottom: '20px' }}>
          Supports CSV files with columns named <code>review</code>, <code>text</code>, or any first column.
        </p>

        <div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
          <label className="btn ghost" style={{ cursor: 'pointer' }}>
            <span>{file ? file.name : 'Select CSV file'}</span>
            <input type="file" accept=".csv" onChange={handleFileUpload} style={{ display: 'none' }} />
          </label>

          {file && (
            <button type="button" className="btn" onClick={() => executeBatch(false)} disabled={loading}>
              {loading ? 'Processing...' : 'Process uploaded file'}
            </button>
          )}

          <span style={{ color: 'var(--muted)', fontSize: '14px' }}>or</span>

          <button type="button" className="btn" onClick={() => executeBatch(true)} disabled={loading}>
            {loading ? 'Analysing...' : 'Load sample 25 IMDB reviews'}
          </button>
        </div>
      </div>

      {error && (
        <div style={{ background: 'var(--neg-subtle)', border: '1px solid var(--neg)', padding: '14px', borderRadius: '4px', color: 'var(--neg)', marginBottom: '24px' }}>
          {error}
        </div>
      )}

      {batchData && (
        <div>
          {/* KPIs */}
          <div className="kpis">
            <div className="kpi">
              <b>{batchData.stats.total}</b>
              <span>Total processed</span>
              <div className="meter"><i style={{ width: '100%' }} /></div>
            </div>
            <div className="kpi">
              <b style={{ color: 'var(--pos)' }}>{batchData.stats.positive_pct}%</b>
              <span>Positive ({batchData.stats.positive})</span>
              <div className="meter"><i style={{ width: `${batchData.stats.positive_pct}%`, background: 'var(--pos)' }} /></div>
            </div>
            <div className="kpi">
              <b style={{ color: 'var(--neg)' }}>{batchData.stats.negative_pct}%</b>
              <span>Negative ({batchData.stats.negative})</span>
              <div className="meter"><i style={{ width: `${batchData.stats.negative_pct}%`, background: 'var(--neg)' }} /></div>
            </div>
            <div className="kpi">
              <b>{batchData.stats.avg_confidence}%</b>
              <span>Mean model confidence</span>
              <div className="meter"><i style={{ width: `${batchData.stats.avg_confidence}%` }} /></div>
            </div>
          </div>

          {/* Filter Bar & Export */}
          <div className="card" style={{ padding: '16px 20px', marginBottom: '20px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px' }}>
              <div style={{ display: 'flex', gap: '8px' }}>
                {['ALL', 'POSITIVE', 'NEGATIVE', 'NEUTRAL'].map((f) => (
                  <button
                    key={f}
                    type="button"
                    className={`chip ${filterSentiment === f ? 'active' : ''}`}
                    onClick={() => setFilterSentiment(f)}
                  >
                    {f} {f === 'ALL' ? `(${batchData.stats.total})` : ''}
                  </button>
                ))}
              </div>

              <button type="button" className="btn ghost sm" onClick={downloadCSV}>
                Download scored CSV
              </button>
            </div>
          </div>

          {/* Table */}
          <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
            <table className="tbl">
              <thead>
                <tr>
                  <th style={{ width: '50px' }}>#</th>
                  <th>Review text</th>
                  <th style={{ width: '130px' }}>Label</th>
                  <th className="num" style={{ width: '110px' }}>Confidence</th>
                  <th style={{ width: '100px' }}>Language</th>
                </tr>
              </thead>
              <tbody>
                {filteredRows.slice(0, 30).map((r) => (
                  <tr key={r.id}>
                    <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--muted)' }}>{r.id}</td>
                    <td>{r.text.length > 140 ? `${r.text.slice(0, 140)}...` : r.text}</td>
                    <td>
                      <span className={`tag ${r.sentiment === 'Positive' ? 'p' : r.sentiment === 'Negative' ? 'n' : 'neutral'}`}>
                        {r.sentiment}
                      </span>
                    </td>
                    <td className="num">{(r.confidence * 100).toFixed(1)}%</td>
                    <td>
                      {r.is_hinglish ? (
                        <span className="tag hinglish">Hinglish</span>
                      ) : (
                        <span style={{ color: 'var(--muted)', fontSize: '13px' }}>English</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

export default TabBatch;
