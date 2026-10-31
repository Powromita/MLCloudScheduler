// src/pages/ModelComparisonPage.jsx — compare every forecaster on one test-period slice
import { useCallback, useEffect, useRef, useState } from 'react';
import toast from 'react-hot-toast';
import { getApiErrorMessage, mlAPI } from '../services/api';
import ForecastChart from '../charts/ForecastChart';
import { ALL_MODELS, MODEL_META, RESOURCES, fmt, fmtPct } from '../constants/modelConfig';
import { Callout, PageHeader, RoleBadge } from '../components/ui';

const exportChart = (ref, filename) => {
  if (!ref?.current) return;
  const a = document.createElement('a');
  a.href = ref.current.toBase64Image('image/png', 1.0);
  a.download = filename;
  a.click();
};

export default function ModelComparisonPage() {
  const [form, setForm] = useState({ steps: 300, seed: 0 });
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [visible, setVisible] = useState(['actual', 'persistence', 'gbr', 'lstm']);
  const chartRef = useRef(null);

  const fetchHistory = useCallback(() =>
    mlAPI.comparisonList().then(r => setHistory(r.data || [])).catch(() => {}), []);
  useEffect(() => { fetchHistory(); }, [fetchHistory]);

  const run = async () => {
    setLoading(true);
    try {
      const res = await mlAPI.compareModels({ pattern: 'bitbrains_trace', ...form });
      setResult(res.data);
      toast.success(`Lowest MAE on this slice: ${MODEL_META[res.data.best_model]?.label ?? '—'}`);
      fetchHistory();
    } catch (e) {
      toast.error(getApiErrorMessage(e, 'Comparison failed'));
    }
    setLoading(false);
  };

  const toggle = (m) => setVisible(v => (v.includes(m) ? v.filter(x => x !== m) : [...v, m]));
  const metrics = result?.metrics || {};
  const models = ALL_MODELS.filter(m => metrics[m]?.ready);

  return (
    <div>
      <PageHeader title="Model Comparison"
        subtitle="Every forecaster, including the naive baselines, on the same slice of the held-out test period." />

      <Callout>
        A single slice is useful for looking at forecasts, but it is one sample. The multi-VM comparison with
        confidence intervals is on the <strong>Results</strong> page. Skill compares each model with
        persistence (repeat the last value) on exactly these windows.
      </Callout>

      <div className="card">
        <div className="section-title">Slice</div>
        <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', alignItems: 'flex-end' }}>
          <div className="form-group" style={{ width: 120, marginBottom: 0 }}>
            <label className="form-label">Steps</label>
            <input type="number" className="form-control" min={50} max={1000} value={form.steps}
                   onChange={e => setForm(f => ({ ...f, steps: +e.target.value }))} />
          </div>
          <div className="form-group" style={{ width: 160, marginBottom: 0 }}>
            <label className="form-label">Start offset (steps)</label>
            <input type="number" className="form-control" min={0} max={1000} value={form.seed}
                   onChange={e => setForm(f => ({ ...f, seed: +e.target.value }))} />
          </div>
          <button className="btn btn-primary" onClick={run} disabled={loading}>
            {loading ? <><span className="loading-spinner" />&nbsp;Evaluating…</> : 'Evaluate all models'}
          </button>
        </div>
      </div>

      {result && (
        <>
          <div className="card">
            <div className="section-title">Accuracy on this slice ({metrics.persistence?.n_windows} forecast windows)</div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Model</th><th>MAE ↓</th><th>RMSE ↓</th><th>Skill ↑</th>
                    {RESOURCES.map(r => <th key={r.key}>{r.short} MAE</th>)}
                    <th>CPU R²</th><th>Hit ±5pp</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map(m => {
                    const d = metrics[m];
                    return (
                      <tr key={m} className={m === result.best_model ? 'row-highlight' : ''}>
                        <td style={{ fontWeight: 700, color: MODEL_META[m].color }}>
                          {MODEL_META[m].label}
                          <RoleBadge model={m} />
                          {m === result.best_model && <span className="badge badge-green" style={{ marginLeft: 6 }}>lowest MAE</span>}
                        </td>
                        <td className="metric-value">{fmt(d.mae, 3)}</td>
                        <td className="metric-value">{fmt(d.rmse, 2)}</td>
                        <td className={`metric-value ${d.skill > 0 ? 'text-good' : d.skill < 0 ? 'text-bad' : ''}`}>
                          {m === 'persistence' ? '—' : fmtPct(d.skill)}
                        </td>
                        {RESOURCES.map(r => <td key={r.key} className="metric-value">{fmt(d[`${r.key}_mae`], 2)}</td>)}
                        <td className="metric-value">{fmt(d.cpu_r2, 3)}</td>
                        <td className="metric-value">{fmtPct(d.accuracy)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div className="section-title" style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>CPU forecast {result.chart?.horizon_minutes} minutes ahead vs actual</span>
              <button className="btn btn-outline btn-sm" onClick={() => exportChart(chartRef, 'forecast-vs-actual.png')}>
                ↓ Export PNG
              </button>
            </div>
            <div style={{ display: 'flex', gap: 8, marginBottom: 14, flexWrap: 'wrap' }}>
              {['actual', ...models].map(m => (
                <button key={m} className={`chip ${visible.includes(m) ? 'active' : ''}`} onClick={() => toggle(m)}>
                  {m === 'actual' ? 'Actual' : MODEL_META[m].label}
                </button>
              ))}
            </div>
            <ForecastChart ref={chartRef} data={result.chart} visibleModels={visible} />
          </div>
        </>
      )}

      <div className="card">
        <div className="section-title">Model notes</div>
        <div className="grid-2">
          {ALL_MODELS.map(m => (
            <div key={m} className="stat-box" style={{ textAlign: 'left' }}>
              <div style={{ fontWeight: 700, color: MODEL_META[m].color, marginBottom: 4 }}>
                {MODEL_META[m].label}<RoleBadge model={m} />
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>{MODEL_META[m].desc}</div>
            </div>
          ))}
        </div>
      </div>

      {history.length > 0 && (
        <div className="card">
          <div className="section-title">Saved comparisons</div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>ID</th><th>Slice</th>{ALL_MODELS.map(m => <th key={m}>{MODEL_META[m].label} MAE</th>)}<th>Lowest</th><th>Created</th></tr>
              </thead>
              <tbody>
                {history.slice(0, 20).map(h => (
                  <tr key={h.id}>
                    <td>#{h.id}</td>
                    <td>{h.seed}…{h.seed + h.series_length}</td>
                    {ALL_MODELS.map(m => (
                      <td key={m} className="metric-value">{fmt(h.metrics?.[m]?.mae ?? h[`${m}_mae`], 3)}</td>
                    ))}
                    <td><span className="badge badge-green">{MODEL_META[h.best_model]?.label ?? h.best_model}</span></td>
                    <td style={{ fontSize: 12 }}>{new Date(h.created_at).toLocaleString()}</td>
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
