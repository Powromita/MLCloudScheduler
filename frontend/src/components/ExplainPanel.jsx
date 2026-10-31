// src/components/ExplainPanel.jsx — "Explain a forecast": CNN-BiLSTM attention for one test-period forecast
import { useState } from 'react';
import { mlAPI } from '../services/api';
import ExplainChart from '../charts/ExplainChart';
import { fmt } from '../constants/modelConfig';

export default function ExplainPanel() {
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await mlAPI.explain({ seed: offset });
      setData(res.data);
    } catch (e) {
      setData(null);
      setError(e?.response?.status === 503
        ? 'Explanations will be available once the CNN-BiLSTM has been retrained with the current code.'
        : (e?.response?.data?.error || e?.message || 'Request failed'));
    }
    setLoading(false);
  };

  return (
    <div className="card">
      <div className="section-title">Explain a forecast</div>
      <div className="text-muted" style={{ fontSize: 12, marginBottom: 12, lineHeight: 1.7 }}>
        Pick a moment in the held-out test period. The chart shows the last 40 steps of CPU the model read,
        the attention weight it gave each part of that window (each bar covers 2 steps), and its P50/P90
        forecast for the next 25 minutes. Attention shows where the model looked, not why: it is not a
        causal explanation.
      </div>
      <div style={{ display: 'flex', gap: 12, alignItems: 'end', flexWrap: 'wrap', marginBottom: 12 }}>
        <div className="form-group" style={{ marginBottom: 0, width: 200 }}>
          <label className="form-label">Offset into test period (steps)</label>
          <input className="form-control" type="number" min={0} max={995} value={offset}
                 onChange={e => setOffset(Math.max(0, +e.target.value))} />
        </div>
        <button className="btn btn-primary" onClick={run} disabled={loading}>
          {loading ? 'Explaining…' : 'Explain'}
        </button>
      </div>
      {error && <div className="callout callout-warn">{error}</div>}
      {data && (
        <>
          <ExplainChart explain={data} />
          <div className="mono text-muted" style={{ fontSize: 12, marginTop: 8 }}>
            Next 5 steps CPU — P50: {(data.p50?.cpu || []).map(v => fmt(v, 1)).join(', ')}
            {data.p90?.cpu && <> · P90: {data.p90.cpu.map(v => fmt(v, 1)).join(', ')}</>}
          </div>
        </>
      )}
    </div>
  );
}
