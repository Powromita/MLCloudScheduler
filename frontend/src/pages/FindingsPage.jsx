// src/pages/FindingsPage.jsx — Scheduler Lab: run schedulers on a test-period slice
import { useEffect, useRef, useState } from 'react';
import toast from 'react-hot-toast';
import { getApiErrorMessage, mlAPI, schedulerAPI } from '../services/api';
import { DemandCapacityChart } from '../charts/ComparisonChart';
import { ResourceCapacityCharts } from '../charts/ResourceCapacityCharts';
import { ALL_MODELS, MODEL_META, deltaClass, fmt } from '../constants/modelConfig';
import { Callout, PageHeader } from '../components/ui';

const HISTORY_KEY = 'scheduler_lab_history_v2';
const MAX_HISTORY = 10;

function loadHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]'); } catch { return []; }
}
function saveHistory(entry) {
  const hist = [entry, ...loadHistory()].slice(0, MAX_HISTORY);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(hist)); } catch { /* storage may be blocked */ }
  return hist;
}

const ROWS = [
  ['Unmet demand (steps where demand > capacity)', 'sla_violation_rate', '%'],
  ['Unmet steps', 'sla_violations', ''],
  ['Overload rate (any resource > 80%)', 'overload_rate', '%'],
  ['Average capacity (units) — cost', 'avg_capacity', ''],
  ['Average CPU utilisation', 'avg_cpu', '%'],
  ['Average memory utilisation', 'avg_memory', '%'],
  ['Scale-up actions', 'scale_up_count', ''],
  ['Scale-down actions', 'scale_down_count', ''],
];

export default function FindingsPage() {
  const [form, setForm] = useState({ steps: 300, seed: 0, target_util: 0.7, model_type: '',
                                     use_margin: true, include_oracle: true });
  const [selectedModel, setSelectedModel] = useState('gbr');
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState(loadHistory);
  const chartRef = useRef(null);

  useEffect(() => {
    mlAPI.status().then(r => setSelectedModel(r.data?.meta?.selected_model || 'gbr')).catch(() => {});
  }, []);

  const run = async () => {
    setRunning(true);
    try {
      const payload = { ...form, model_type: form.model_type || null };
      const res = await schedulerAPI.compare(payload);
      setResult(res.data);
      setHistory(saveHistory({
        timestamp: new Date().toISOString(), ...payload,
        model: res.data.predictive?.forecast_model,
        reactive: res.data.reactive?.sla_violation_rate, predictive: res.data.predictive?.sla_violation_rate,
        oracle: res.data.oracle?.sla_violation_rate,
        r_cap: res.data.reactive?.avg_capacity, p_cap: res.data.predictive?.avg_capacity,
      }));
      toast.success('Simulation complete');
    } catch (e) {
      toast.error(getApiErrorMessage(e, 'Simulation failed'));
    }
    setRunning(false);
  };

  const r = result?.reactive;
  const p = result?.predictive;
  const o = result?.oracle;
  const set = (k, v) => setForm(f => ({ ...f, [k]: v }));

  return (
    <div>
      <PageHeader title="Scheduler Lab"
        subtitle="Run the reactive and predictive schedulers (and the perfect-forecast oracle) on a slice of the held-out test period." />

      <Callout>
        One slice of one VM is an <strong>illustration</strong>, not evidence — results vary a lot between
        slices. The conclusions come from the multi-VM study on the <strong>Results</strong> page. All runs use
        the test period only, with the 64 steps before the slice as history.
      </Callout>

      <div className="card">
        <div className="section-title">Settings</div>
        <div style={{ display: 'flex', gap: 16, alignItems: 'end', flexWrap: 'wrap' }}>
          <div className="form-group" style={{ marginBottom: 0, width: 110 }}>
            <label className="form-label">Steps</label>
            <input className="form-control" type="number" min={50} max={1000} value={form.steps}
                   onChange={e => set('steps', +e.target.value)} />
          </div>
          <div className="form-group" style={{ marginBottom: 0, width: 150 }}>
            <label className="form-label">Start offset (steps)</label>
            <input className="form-control" type="number" min={0} max={1000} value={form.seed}
                   onChange={e => set('seed', +e.target.value)} />
          </div>
          <div className="form-group" style={{ marginBottom: 0, width: 150 }}>
            <label className="form-label">Target utilisation</label>
            <select className="form-control" value={form.target_util} onChange={e => set('target_util', +e.target.value)}>
              {[0.5, 0.6, 0.7, 0.8, 0.9].map(t => <option key={t} value={t}>{Math.round(t * 100)}%</option>)}
            </select>
          </div>
          <div className="form-group" style={{ marginBottom: 0, width: 200 }}>
            <label className="form-label">Forecast model</label>
            <select className="form-control" value={form.model_type} onChange={e => set('model_type', e.target.value)}>
              <option value="">Proposed model ({MODEL_META[selectedModel]?.label})</option>
              {ALL_MODELS.map(m => <option key={m} value={m}>{MODEL_META[m].label}</option>)}
            </select>
          </div>
          <label style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: 13, color: 'var(--text-secondary)' }}>
            <input type="checkbox" checked={form.use_margin} onChange={e => set('use_margin', e.target.checked)} />
            adaptive margin
          </label>
          <label style={{ display: 'flex', gap: 6, alignItems: 'center', fontSize: 13, color: 'var(--text-secondary)' }}>
            <input type="checkbox" checked={form.include_oracle} onChange={e => set('include_oracle', e.target.checked)} />
            include oracle
          </label>
          <button className="btn btn-primary" disabled={running} onClick={run}>
            {running ? 'Running…' : 'Run simulation'}
          </button>
        </div>
      </div>

      {r && p && (
        <>
          <div className="card">
            <div className="section-title">
              Results — {r.steps} steps · target {Math.round(r.target_util * 100)}% · predictive uses{' '}
              {MODEL_META[p.forecast_model]?.label ?? p.forecast_model}{p.use_margin ? ' + adaptive margin' : ''}
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Metric</th><th>Reactive (baseline)</th><th>Predictive (proposed)</th>{o && <th>Oracle (bound)</th>}</tr>
                </thead>
                <tbody>
                  {ROWS.map(([label, key, unit]) => (
                    <tr key={key}>
                      <td style={{ fontWeight: 600 }}>{label}</td>
                      <td className="metric-value">{fmt(r[key])}{unit}</td>
                      <td className={`metric-value ${['sla_violation_rate', 'sla_violations', 'overload_rate', 'avg_capacity'].includes(key) ? deltaClass(p[key], r[key]) : ''}`}>
                        {fmt(p[key])}{unit}
                      </td>
                      {o && <td className="metric-value text-muted">{fmt(o[key])}{unit}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
              Green/red compares predictive with reactive. Lower unmet demand at higher capacity is a trade-off,
              not a free win — check the equal-cost column on the Results page.
            </div>
          </div>

          <div className="card">
            <div className="section-title">Demand vs capacity, all four resources</div>
            {result.demand ? (
              <ResourceCapacityCharts demand={result.demand} runs={[
                { key: 'reactive', label: 'Reactive', capacity: r.actions.map(a => a.capacity) },
                { key: 'predictive', label: 'Predictive', capacity: p.actions.map(a => a.capacity) },
                ...(o ? [{ key: 'oracle', label: 'Oracle', capacity: o.actions.map(a => a.capacity) }] : []),
              ]} />
            ) : (
              <DemandCapacityChart ref={chartRef} runs={[
                { key: 'reactive', label: 'Reactive', actions: r.actions },
                { key: 'predictive', label: 'Predictive', actions: p.actions },
                ...(o ? [{ key: 'oracle', label: 'Oracle', actions: o.actions }] : []),
              ]} />
            )}
          </div>

          <div className="card">
            <div className="section-title">Overload steps by resource (&gt; 80–85% utilisation)</div>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Resource</th><th>Reactive</th><th>Predictive</th>{o && <th>Oracle</th>}</tr></thead>
                <tbody>
                  {[['CPU', 'overload_cpu_count'], ['Memory', 'overload_memory_count'],
                    ['Network', 'overload_network_count'], ['Disk', 'overload_disk_count']].map(([l, k]) => (
                    <tr key={k}>
                      <td>{l}</td><td className="metric-value">{r[k]}</td>
                      <td className={`metric-value ${deltaClass(p[k], r[k])}`}>{p[k]}</td>
                      {o && <td className="metric-value text-muted">{o[k]}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {history.length > 0 && (
        <div className="card">
          <div className="section-title" style={{ display: 'flex', justifyContent: 'space-between' }}>
            <span>Recent runs (this browser)</span>
            <button className="btn btn-outline btn-sm" onClick={() => { localStorage.removeItem(HISTORY_KEY); setHistory([]); }}>
              Clear
            </button>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>When</th><th>Slice</th><th>Target</th><th>Model</th><th>Margin</th>
                    <th>Unmet: reactive</th><th>predictive</th><th>oracle</th><th>Capacity R / P</th></tr>
              </thead>
              <tbody>
                {history.map((h, i) => (
                  <tr key={i}>
                    <td style={{ fontSize: 12 }}>{new Date(h.timestamp).toLocaleString()}</td>
                    <td>{h.seed}…{h.seed + h.steps}</td>
                    <td>{Math.round(h.target_util * 100)}%</td>
                    <td>{MODEL_META[h.model]?.label ?? h.model}</td>
                    <td>{h.use_margin ? 'yes' : 'no'}</td>
                    <td className="metric-value">{fmt(h.reactive)}%</td>
                    <td className={`metric-value ${deltaClass(h.predictive, h.reactive)}`}>{fmt(h.predictive)}%</td>
                    <td className="metric-value text-muted">{h.oracle != null ? `${fmt(h.oracle)}%` : '—'}</td>
                    <td className="metric-value">{fmt(h.r_cap)} / {fmt(h.p_cap)}</td>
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
