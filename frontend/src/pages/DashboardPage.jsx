// src/pages/DashboardPage.jsx — research overview
import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { mlAPI } from '../services/api';
import { ALL_MODELS, MODEL_META, fmt, fmtP, fmtPct } from '../constants/modelConfig';
import { Callout, Loading, PageHeader, RoleBadge, StatBox } from '../components/ui';

export default function DashboardPage() {
  const [status, setStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchAll = useCallback(async () => {
    const [s, r] = await Promise.allSettled([mlAPI.status(), mlAPI.experimentResults()]);
    if (s.status === 'fulfilled') setStatus(s.value.data);
    if (r.status === 'fulfilled') setResults(r.value.data);
    setLoading(false);
  }, []);

  useEffect(() => { fetchAll(); }, [fetchAll]);

  const meta = status?.meta || {};
  const selected = results?.meta?.selected_model || meta.selected_model;
  const f = results?.forecast?.[selected];
  const target = results?.meta?.default_target;
  const sched = (delay, name) => results?.scheduling?.[delay]?.[name]?.[String(target)];

  return (
    <div>
      <PageHeader
        title="Research Overview"
        subtitle="ML-based adaptive cloud resource scheduling — can forecasts of demand beat reactive autoscaling?"
      />

      <div className="card">
        <div className="section-title">Research question</div>
        <div className="prose">
          <p>
            Reactive autoscalers add capacity only <em>after</em> they see load rise, and new capacity takes
            minutes to start, so sudden increases go unserved for a while. This project forecasts CPU, memory,
            network and disk demand 5–25 minutes ahead and uses the forecasts to provision capacity in advance.
          </p>
          <p>
            <strong>Proposed model:</strong> a CNN-BiLSTM with attention, per-window normalisation and P50/P90
            outputs (<Link to="/model">details</Link>). It is compared with naive baselines (persistence, moving
            average), an ML baseline (GBR) and a statistical baseline (ARIMA). An adaptive ensemble of the
            CNN-BiLSTM and GBR is tested as an additional contribution.
          </p>
          <p>
            <strong>Hypothesis:</strong> on real cloud traces, forecast-driven scaling leaves less demand
            unmet than reactive scaling at the same average capacity. It is tested on the held-out test period of{' '}
            {results?.meta?.n_vms ?? 'many'} Bitbrains VMs against naive baselines and a perfect-forecast oracle.
          </p>
        </div>
      </div>

      {loading ? <Loading /> : (
        <>
          {results?.available ? (
            <div className="card">
              <div className="section-title" style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span>Key findings (test period, {results.meta.n_vms} VMs)</span>
                <Link to="/results" className="btn btn-outline btn-sm">Full results →</Link>
              </div>
              <div className="grid-4" style={{ marginBottom: 16 }}>
                {selected !== 'lstm' && results.forecast?.lstm && (
                  <StatBox label="CNN-BiLSTM (proposed) vs persistence" value={fmtPct(results.forecast.lstm.skill_mean)}
                           sub={`lower error on ${results.forecast.lstm.beats_persistence_vms}/${results.meta.n_vms} VMs · p=${fmtP(results.forecast.lstm.p_vs_persistence_holm)}`}
                           color={results.forecast.lstm.skill_mean > 0 ? 'var(--green)' : 'var(--red)'} />
                )}
                <StatBox label={`${MODEL_META[selected]?.label} vs persistence`} value={fmtPct(f?.skill_mean)}
                         sub={`lower error on ${f?.beats_persistence_vms}/${results.meta.n_vms} VMs · p=${fmtP(f?.p_vs_persistence_holm)}`}
                         color={f?.skill_mean > 0 ? 'var(--green)' : 'var(--red)'} />
                {(results.meta.delays || []).slice(0, 2).map(d => (
                  <StatBox key={d} label={`Unmet demand, ${d * 5}-min start-up`}
                           value={`${fmt(sched(d, 'reactive')?.sla_violation_rate?.mean)}% → ${fmt(sched(d, `predictive:${selected}+margin`)?.sla_violation_rate?.mean)}%`}
                           sub={`reactive → ${MODEL_META[selected]?.label} + margin @ ${Math.round(target * 100)}% target`} />
                ))}
                <StatBox label="Oracle bound" value={`${fmt(sched(results.meta.delays?.[0], 'oracle')?.sla_violation_rate?.mean)}%`}
                         sub="unmet demand with a perfect forecast" />
              </div>
              <Callout>
                Capacity cost differs between these schedulers, so the Results page also compares them at
                <strong> equal average capacity</strong> and against <strong>reactive + the same adaptive margin</strong>.
                Read those columns before drawing conclusions.
              </Callout>
            </div>
          ) : (
            <Callout tone="warn">
              Experiment results are not generated yet. Run <code className="mono">make experiments</code>, then open Results.
            </Callout>
          )}

          <div className="card">
            <div className="section-title">Models — test-period accuracy on the training VM</div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr><th>Model</th><th>Description</th><th>MAE ↓</th><th>RMSE ↓</th><th>Skill ↑</th><th>CPU R²</th><th>Status</th></tr>
                </thead>
                <tbody>
                  {ALL_MODELS.map(m => {
                    const s = status?.[m];
                    return (
                      <tr key={m} className={m === selected ? 'row-highlight' : ''}>
                        <td style={{ fontWeight: 700, color: MODEL_META[m].color }}>
                          {MODEL_META[m].label}
                          <RoleBadge model={m} />
                          {m === selected && <span className="badge badge-blue" style={{ marginLeft: 6 }}>used by scheduler</span>}
                        </td>
                        <td style={{ fontSize: 12, color: 'var(--text-muted)' }}>{MODEL_META[m].desc}</td>
                        <td className="metric-value">{fmt(s?.mae, 3)}</td>
                        <td className="metric-value">{fmt(s?.rmse, 2)}</td>
                        <td className={`metric-value ${s?.skill > 0 ? 'text-good' : s?.skill < 0 ? 'text-bad' : ''}`}>
                          {m === 'persistence' ? '—' : fmtPct(s?.skill)}
                        </td>
                        <td className="metric-value">{fmt(s?.r2, 3)}</td>
                        <td>
                          <span className={`badge ${s?.ready ? 'badge-green' : 'badge-red'}`}>
                            {s?.baseline ? 'baseline' : s?.ready ? 'trained' : 'untrained'}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            {meta.selection_rule && (
              <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
                Scheduling model chosen by {meta.selection_rule}.
              </div>
            )}
          </div>
        </>
      )}

      <div className="card">
        <div className="section-title">Pipeline</div>
        <div className="grid-4">
          {[
            ['01', 'Data', 'Bitbrains GWA-T-12 traces → CPU, memory, network, disk on a 0–100 scale. Split 70/10/20 in time order.', '/real-world'],
            ['02', 'Train', 'CNN-BiLSTM (proposed), baselines and the adaptive ensemble — training segments only.', '/model'],
            ['03', 'Simulate', 'Reactive, predictive and oracle schedulers with the same sizing rule and start-up delay.', '/findings'],
            ['04', 'Evaluate', 'Test segments of many VMs; confidence intervals and paired significance tests.', '/results'],
          ].map(([n, title, desc, to]) => (
            <Link key={n} to={to} style={{ textDecoration: 'none' }}>
              <div className="stat-box" style={{ textAlign: 'left', height: '100%' }}>
                <div className="stat-label">Step {n}</div>
                <div style={{ fontWeight: 700, fontSize: 13, marginBottom: 6, color: 'var(--text-primary)' }}>{title}</div>
                <div style={{ fontSize: 12, color: 'var(--text-muted)', lineHeight: 1.7 }}>{desc}</div>
              </div>
            </Link>
          ))}
        </div>
      </div>
    </div>
  );
}
