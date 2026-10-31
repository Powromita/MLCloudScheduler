// src/components/ValidationCard.jsx — re-run the multi-VM forecast validation from the browser
import { useState } from 'react';
import toast from 'react-hot-toast';
import { getApiErrorMessage, mlAPI, runJob } from '../services/api';
import { ALL_MODELS, MODEL_META, fmt, fmtP, fmtPct } from '../constants/modelConfig';

export default function ValidationCard() {
  const [nVms, setNVms] = useState(10);
  const [stride, setStride] = useState(3);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [progress, setProgress] = useState('');

  const run = async () => {
    setRunning(true);
    try {
      const job = await runJob(() => mlAPI.runStatisticalValidation({ n_vms: nVms, stride }),
                               { onUpdate: j => setProgress(j?.progress || j?.status || '') });
      setResult(job.result);
      toast.success(`Validated on ${job.result.n_vms} VMs in ${job.result.elapsed_seconds}s`);
    } catch (e) {
      toast.error(getApiErrorMessage(e, 'Validation failed'));
    }
    setRunning(false);
    setProgress('');
  };

  const models = result ? ALL_MODELS.filter(m => result.forecast?.[m]) : [];

  return (
    <div className="card no-print">
      <div className="section-title">Re-run forecast validation</div>
      <div className="text-muted" style={{ fontSize: 12, marginBottom: 12 }}>
        Re-checks forecast accuracy live on the test periods of the training VM plus N unseen VMs
        (forecasting only; about a minute for 10 VMs). The tables above come from the full offline run.
      </div>
      <div style={{ display: 'flex', gap: 16, alignItems: 'end', flexWrap: 'wrap' }}>
        <div className="form-group" style={{ marginBottom: 0, width: 160 }}>
          <label className="form-label">Unseen VMs (0–30)</label>
          <input className="form-control" type="number" min={0} max={30} value={nVms}
                 onChange={e => setNVms(Math.max(0, Math.min(30, +e.target.value)))} />
        </div>
        <div className="form-group" style={{ marginBottom: 0, width: 180 }}>
          <label className="form-label">Forecast every N steps</label>
          <select className="form-control" value={stride} onChange={e => setStride(+e.target.value)}>
            {[1, 3, 6].map(s => <option key={s} value={s}>{s} ({s * 5} min)</option>)}
          </select>
        </div>
        <button className="btn btn-primary" disabled={running} onClick={run}>
          {running ? <><span className="loading-spinner" />&nbsp;Running…</> : 'Run validation'}
        </button>
        {running && progress && <span className="text-muted" style={{ fontSize: 12 }}>{progress}</span>}
      </div>
      {result && (
        <div className="table-wrap" style={{ marginTop: 16 }}>
          <table>
            <thead>
              <tr><th>Model</th><th>Mean MAE</th><th>95% CI</th><th>Skill</th><th>Beats persistence</th><th>p (Holm)</th></tr>
            </thead>
            <tbody>
              {models.map(m => {
                const f = result.forecast[m];
                return (
                  <tr key={m}>
                    <td style={{ fontWeight: 700, color: MODEL_META[m].color }}>{MODEL_META[m].label}</td>
                    <td className="metric-value">{fmt(f.mae_mean, 3)}</td>
                    <td className="mono text-muted">[{fmt(f.mae_ci95?.[0])}, {fmt(f.mae_ci95?.[1])}]</td>
                    <td className={`metric-value ${f.skill_mean > 0 ? 'text-good' : f.skill_mean < 0 ? 'text-bad' : ''}`}>
                      {m === 'persistence' ? '—' : fmtPct(f.skill_mean)}
                    </td>
                    <td>{m === 'persistence' ? '—' : `${f.beats_persistence_vms} / ${result.n_vms}`}</td>
                    <td className="mono">{m === 'persistence' ? '—' : fmtP(f.p_vs_persistence_holm)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
