// src/pages/StatisticalValidationPage.jsx — forecast validation across independent VMs
import { useCallback, useEffect, useState } from 'react';
import toast from 'react-hot-toast';
import { getApiErrorMessage, mlAPI } from '../services/api';
import { ALL_MODELS, LEARNED_MODELS, MODEL_META, fmt, fmtP, fmtPct } from '../constants/modelConfig';
import { Callout, PageHeader, RoleBadge, StatBox } from '../components/ui';

export default function StatisticalValidationPage() {
  const [nVms, setNVms] = useState(10);
  const [stride, setStride] = useState(3);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState(null);
  const [past, setPast] = useState([]);

  const fetchPast = useCallback(() =>
    mlAPI.getStatisticalValidation().then(r => {
      setPast(r.data || []);
      if (!result && r.data?.[0]?.full_results?.forecast) setResult(r.data[0].full_results);
    }).catch(() => {}), [result]);
  useEffect(() => { fetchPast(); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const run = async () => {
    setRunning(true);
    toast(`Evaluating ${nVms + 1} VMs — this takes a minute or two…`, { duration: 5000 });
    try {
      const res = await mlAPI.runStatisticalValidation({ n_vms: nVms, stride });
      setResult(res.data);
      toast.success(`Done in ${res.data.elapsed_seconds}s`);
      fetchPast();
    } catch (e) {
      toast.error(getApiErrorMessage(e, 'Validation failed'));
    }
    setRunning(false);
  };

  const models = result ? ALL_MODELS.filter(m => result.forecast?.[m]) : [];
  const learned = models.filter(m => LEARNED_MODELS.includes(m));

  return (
    <div>
      <PageHeader title="Multi-VM Validation"
        subtitle="Are the forecasts better than naive ones on VMs the models never saw? One independent sample per VM." />

      <Callout>
        Models are trained once on the training VM. Each evaluation VM contributes its last 20% (test period).
        Each model's MAE is compared with persistence on the same VMs using a paired Wilcoxon signed-rank test,
        Holm-corrected. This replaces the earlier version, which treated 20 overlapping windows of the
        training trace as independent runs. The full study including scheduling is on the <strong>Results</strong> page.
      </Callout>

      <div className="card">
        <div className="section-title">Run</div>
        <div style={{ display: 'flex', gap: 16, alignItems: 'end', flexWrap: 'wrap' }}>
          <div className="form-group" style={{ marginBottom: 0, width: 170 }}>
            <label className="form-label">Unseen VMs (0–30)</label>
            <input className="form-control" type="number" min={0} max={30} value={nVms}
                   onChange={e => setNVms(Math.max(0, Math.min(30, +e.target.value)))} />
          </div>
          <div className="form-group" style={{ marginBottom: 0, width: 190 }}>
            <label className="form-label">Forecast every N steps</label>
            <select className="form-control" value={stride} onChange={e => setStride(+e.target.value)}>
              {[1, 3, 6].map(s => <option key={s} value={s}>{s} ({s * 5} min)</option>)}
            </select>
          </div>
          <button className="btn btn-primary" disabled={running} onClick={run}>
            {running ? <><span className="loading-spinner" />&nbsp;Running…</> : 'Run validation'}
          </button>
        </div>
      </div>

      {result && (
        <>
          <div className="grid-4" style={{ marginBottom: 24 }}>
            <StatBox label="VMs evaluated" value={result.n_vms} sub="training VM + unseen VMs" />
            {learned.slice(0, 3).map(m => (
              <StatBox key={m} label={`${MODEL_META[m].label} skill`} value={fmtPct(result.forecast[m].skill_mean)}
                       sub={`beats persistence on ${result.forecast[m].beats_persistence_vms}/${result.n_vms} · p=${fmtP(result.forecast[m].p_vs_persistence_holm)}`}
                       color={result.forecast[m].skill_mean > 0 ? 'var(--green)' : 'var(--red)'} />
            ))}
          </div>

          <div className="card">
            <div className="section-title">Summary across VMs</div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Model</th><th>Mean MAE</th><th>95% CI</th><th>Skill</th><th>Beats persistence</th>
                      <th>p (Holm)</th><th>Median CPU R²</th><th>Best learned model on</th></tr>
                </thead>
                <tbody>
                  {models.map(m => {
                    const f = result.forecast[m];
                    return (
                      <tr key={m}>
                        <td style={{ fontWeight: 700, color: MODEL_META[m].color }}>{MODEL_META[m].label}<RoleBadge model={m} /></td>
                        <td className="metric-value">{fmt(f.mae_mean, 3)}</td>
                        <td className="mono text-muted">[{fmt(f.mae_ci95?.[0])}, {fmt(f.mae_ci95?.[1])}]</td>
                        <td className={`metric-value ${f.skill_mean > 0 ? 'text-good' : f.skill_mean < 0 ? 'text-bad' : ''}`}>
                          {m === 'persistence' ? '—' : fmtPct(f.skill_mean)}
                        </td>
                        <td>{m === 'persistence' ? '—' : `${f.beats_persistence_vms} / ${result.n_vms}`}</td>
                        <td className="mono">{m === 'persistence' ? '—' : fmtP(f.p_vs_persistence_holm)}</td>
                        <td className="metric-value">{fmt(f.cpu_r2_median, 3)}</td>
                        <td>{LEARNED_MODELS.includes(m) ? `${result.win_counts?.[m] ?? 0} VMs` : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div className="section-title">Per VM (test-period MAE)</div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>VM</th><th>Mean CPU</th>{models.map(m => <th key={m}>{MODEL_META[m].label}</th>)}<th>Best learned</th></tr>
                </thead>
                <tbody>
                  {result.per_vm?.map(row => (
                    <tr key={row.vm}>
                      <td className="mono">{row.vm}</td>
                      <td>{fmt(row.mean_cpu_test ?? row.mean_cpu, 1)}%</td>
                      {models.map(m => (
                        <td key={m} className={`metric-value ${m !== 'persistence' && row[`${m}_mae`] < row.persistence_mae ? 'text-good' : ''}`}>
                          {fmt(row[`${m}_mae`], 2)}
                        </td>
                      ))}
                      <td><span className="badge badge-green">{MODEL_META[row.winner]?.label ?? '—'}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="text-muted" style={{ fontSize: 12, marginTop: 8 }}>Green = lower error than persistence on that VM.</div>
          </div>
        </>
      )}

      {past.length > 0 && (
        <div className="card">
          <div className="section-title">Previous runs</div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>ID</th><th>VMs</th><th>Time</th><th>Created</th><th></th></tr></thead>
              <tbody>
                {past.map(p => (
                  <tr key={p.id}>
                    <td>#{p.id}</td><td>{p.n_vms}</td><td>{fmt(p.elapsed_seconds, 0)} s</td>
                    <td style={{ fontSize: 12 }}>{p.created_at ? new Date(p.created_at).toLocaleString() : '—'}</td>
                    <td>
                      {p.full_results?.forecast && (
                        <button className="btn btn-outline btn-sm" onClick={() => setResult(p.full_results)}>Show</button>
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
