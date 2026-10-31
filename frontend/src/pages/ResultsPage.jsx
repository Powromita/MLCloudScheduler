// src/pages/ResultsPage.jsx — multi-VM experiment results (outputs/experiments/summary.json)
import { useEffect, useMemo, useState } from 'react';
import { getApiErrorMessage, mlAPI } from '../services/api';
import { ALL_MODELS, MODEL_META, fmt, fmtP, fmtPct, schedulerLabel } from '../constants/modelConfig';
import { Callout, Empty, Loading, PageHeader, RoleBadge, StatBox } from '../components/ui';
import SkillVsLoadChart from '../charts/SkillVsLoadChart';
import PerResourceAccuracy from '../components/PerResourceAccuracy';
import ValidationCard from '../components/ValidationCard';

const ci = (pair, d = 2) => (pair && pair[0] != null ? `[${fmt(pair[0], d)}, ${fmt(pair[1], d)}]` : '');
const FIGURES = {
  'fig_pareto.png': 'Cost vs unmet demand — every point is one target utilisation, averaged over VMs.',
  'fig_mae_by_horizon.png': 'Forecast error grows with the horizon (5 → 25 minutes ahead).',
  'fig_skill_by_vm.png': 'Skill vs persistence on each VM. Above the line = better than repeating the last value.',
};

function schedulerOrder(names, selected) {
  const first = ['reactive', 'predictive:persistence+margin', `predictive:${selected}`,
                 `predictive:${selected}+margin`, `predictive:${selected}+margin+anomaly`, 'oracle'];
  const rest = names.filter(n => !first.includes(n)).sort();
  return [...first.filter(n => names.includes(n)), ...rest];
}

export default function ResultsPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [delay, setDelay] = useState(null);
  const [target, setTarget] = useState(null);
  const [showAll, setShowAll] = useState(false);

  useEffect(() => {
    mlAPI.experimentResults()
      .then(r => {
        setData(r.data);
        if (r.data?.meta) {
          setDelay(String(r.data.meta.default_delay ?? r.data.meta.delays?.[0]));
          setTarget(String(r.data.meta.default_target));
        }
      })
      .catch(e => setError(getApiErrorMessage(e)));
  }, []);

  const meta = data?.meta || {};
  const selected = meta.selected_model || 'gbr';
  const block = data?.scheduling?.[delay] || {};
  const eqBlock = data?.equal_cost?.[delay] || {};

  const headline = useMemo(() => {
    if (!data?.forecast) return null;
    const f = data.forecast[selected];
    const get = (name, t = target, d = delay) => data.scheduling?.[d]?.[name]?.[t];
    return { f, get };
  }, [data, selected, target, delay]);

  if (error) return <div><PageHeader title="Results" /><Callout tone="warn">{error}</Callout></div>;
  if (!data) return <Loading />;
  if (!data.available) {
    return (
      <div>
        <PageHeader title="Results" subtitle="Multi-VM experiment results" />
        <Callout tone="warn">
          No results yet. From the project root run <code className="mono">make experiments</code> (about
          10 minutes), then reload this page.
        </Callout>
      </div>
    );
  }

  const names = schedulerOrder(Object.keys(block), selected)
    .filter(n => showAll || !n.startsWith('predictive:') || n.includes(selected) || n.includes('persistence'));
  const tests = Object.entries(data.tests || {})
    .filter(([, t]) => String(t.delay) === delay && String(t.target_util) === target);
  const reactive = block.reactive?.[target];
  const predM = block[`predictive:${selected}+margin`]?.[target];
  const reactM = block['predictive:persistence+margin']?.[target];
  const oracle = block.oracle?.[target];

  return (
    <div>
      <PageHeader
        title="Results"
        subtitle={`Held-out test period of ${meta.n_vms} VMs (the training VM plus ${meta.n_vms - 1} it never saw). One sample per VM.`}
      />

      <Callout>
        <strong>How to read this page.</strong> Models were trained only on the first 70% of one VM. Model
        choices were made on the next 10% (validation). Every number here comes from the last 20% (test) of
        each VM. Means are shown with 95% bootstrap confidence intervals across VMs; p-values are paired
        Wilcoxon signed-rank tests across VMs with Holm correction for multiple comparisons.
        Scheduling model: <strong>{MODEL_META[selected]?.label ?? selected}</strong> ({meta.selection_rule || 'the proposed model'}).
      </Callout>

      {/* ── Headline numbers ─────────────────────────────────── */}
      {headline?.f && (
        <div className="grid-4" style={{ marginBottom: 24 }}>
          <StatBox label={`${MODEL_META[selected]?.label} skill vs persistence`}
                   value={fmtPct(headline.f.skill_mean)}
                   sub={`95% CI ${ci(headline.f.skill_ci95?.map(v => v * 100), 1)} % · p=${fmtP(headline.f.p_vs_persistence_holm)}`}
                   color={headline.f.skill_mean > 0 ? 'var(--green)' : 'var(--red)'} />
          <StatBox label="Beats persistence on"
                   value={`${headline.f.beats_persistence_vms} / ${meta.n_vms} VMs`} sub="lower test MAE" />
          <StatBox label={`Unmet demand @ ${Math.round(target * 100)}% target`}
                   value={`${fmt(reactive?.sla_violation_rate?.mean)}% → ${fmt(predM?.sla_violation_rate?.mean)}%`}
                   sub={`reactive → ${MODEL_META[selected]?.label} + margin`} />
          <StatBox label="Oracle (perfect forecast)"
                   value={`${fmt(oracle?.sla_violation_rate?.mean)}%`}
                   sub={`at ${fmt(oracle?.avg_capacity?.mean)} units — the upper bound`} />
        </div>
      )}

      {/* ── Forecasting ──────────────────────────────────────── */}
      <div className="card">
        <div className="section-title">Forecast accuracy (5-step horizon, all four resources)</div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th><th>MAE (pp) ↓</th><th>95% CI</th><th>RMSE ↓</th>
                <th>Skill vs persistence ↑</th><th>Beats persistence</th><th>p (Holm)</th>
                <th>Median CPU R²</th><th>Hit rate ±5pp</th>
              </tr>
            </thead>
            <tbody>
              {ALL_MODELS.filter(m => data.forecast[m]).map(m => {
                const f = data.forecast[m];
                return (
                  <tr key={m} className={m === selected ? 'row-highlight' : ''}>
                    <td style={{ fontWeight: 700, color: MODEL_META[m].color }}>
                      {MODEL_META[m].label}
                      <RoleBadge model={m} />
                      {m === selected && <span className="badge badge-blue" style={{ marginLeft: 6 }}>used by scheduler</span>}
                    </td>
                    <td className="metric-value">{fmt(f.mae_mean, 3)}</td>
                    <td className="text-muted mono">{ci(f.mae_ci95)}</td>
                    <td className="metric-value">{fmt(f.rmse_mean, 2)}</td>
                    <td className={`metric-value ${f.skill_mean > 0 ? 'text-good' : f.skill_mean < 0 ? 'text-bad' : ''}`}>
                      {m === 'persistence' ? '—' : fmtPct(f.skill_mean)}
                    </td>
                    <td>{m === 'persistence' ? '—' : `${f.beats_persistence_vms} / ${meta.n_vms}`}</td>
                    <td className="mono">{m === 'persistence' ? '—' : fmtP(f.p_vs_persistence_holm)}</td>
                    <td className="metric-value">{fmt(f.cpu_r2_median, 3)}</td>
                    <td className="metric-value">{fmtPct(f.accuracy_mean)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
          MAE is in percentage points of utilisation, averaged over CPU, memory, network and disk and over
          the 5 horizons. Skill = 1 − MAE / MAE of persistence on the same windows.
        </div>
      </div>

      {/* ── Accuracy vs workload level ───────────────────────── */}
      {data.per_vm?.length > 0 && (
        <div className="card">
          <div className="section-title">Accuracy vs workload level</div>
          <SkillVsLoadChart perVm={data.per_vm} />
          <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
            One point per VM and model. Above the red line the model is more accurate than repeating the last
            value on that VM. The spread across load levels shows where each model generalises and where it does not.
          </div>
          {data.interval?.lstm?.coverage_p90 != null && (
            <Callout tone={Math.abs(data.interval.lstm.coverage_p90 - 0.9) <= 0.05 ? 'good' : 'warn'}>
              <strong>CNN-BiLSTM P90 coverage:</strong> {fmtPct(data.interval.lstm.coverage_p90)} of actual values fell at or
              below the predicted P90 (target 90%). Close to 90% means the upper forecast is well calibrated.
            </Callout>
          )}
        </div>
      )}

      {/* ── Per-resource accuracy ────────────────────────────── */}
      <div className="card">
        <div className="section-title">Per-resource accuracy (mean MAE over VMs)</div>
        <PerResourceAccuracy forecast={data.forecast} />
      </div>

      {/* ── Scheduling ───────────────────────────────────────── */}
      <div className="card">
        <div className="section-title" style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 12 }}>
          <span>Scheduling outcomes</span>
          <span style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
            {(meta.delays || []).map(d => (
              <button key={d} className={`chip ${String(d) === delay ? 'active' : ''}`} onClick={() => setDelay(String(d))}>
                start-up delay {d * (meta.step_minutes || 5)} min
              </button>
            ))}
            <select className="form-control" style={{ width: 150 }} value={target} onChange={e => setTarget(e.target.value)}>
              {(meta.targets || []).map(t => <option key={t} value={String(t)}>target {Math.round(t * 100)}%</option>)}
            </select>
            <button className="chip" onClick={() => setShowAll(s => !s)}>{showAll ? 'fewer rows' : 'all models'}</button>
          </span>
        </div>

        {reactive && predM && reactM && (
          <Callout tone={predM.sla_violation_rate.mean < reactM.sla_violation_rate.mean ? 'good' : 'warn'}>
            At a {Math.round(target * 100)}% target and {Number(delay) * 5}-minute start-up delay, reactive leaves demand
            unmet in <strong>{fmt(reactive.sla_violation_rate.mean)}%</strong> of steps.
            {' '}{MODEL_META[selected]?.label} + adaptive margin: <strong>{fmt(predM.sla_violation_rate.mean)}%</strong> at{' '}
            {fmt(predM.avg_capacity.mean)} units; reactive + the same margin: <strong>{fmt(reactM.sla_violation_rate.mean)}%</strong> at{' '}
            {fmt(reactM.avg_capacity.mean)} units. The fairest comparison is the last column: unmet demand when each
            scheduler is run at the <em>same average capacity</em> as reactive.
          </Callout>
        )}

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Scheduler</th><th>Unmet demand ↓</th><th>95% CI</th><th>Overload &gt;80% ↓</th>
                <th>Avg capacity (cost) ↓</th><th>Scale-ups</th><th>Unmet at reactive's cost ↓</th>
              </tr>
            </thead>
            <tbody>
              {names.map(n => {
                const e = block[n]?.[target];
                if (!e) return null;
                const eq = eqBlock[n]?.[target]?.unmet_at_equal_capacity;
                return (
                  <tr key={n} className={n === `predictive:${selected}+margin` ? 'row-highlight' : ''}>
                    <td style={{ fontWeight: 600 }}>{schedulerLabel(n)}</td>
                    <td className="metric-value">{fmt(e.sla_violation_rate.mean)}%</td>
                    <td className="text-muted mono">{ci(e.sla_violation_rate.ci95)}</td>
                    <td className="metric-value">{fmt(e.overload_rate.mean)}%</td>
                    <td className="metric-value">{fmt(e.avg_capacity.mean)}</td>
                    <td>{fmt(e.scale_up_count.mean, 1)}</td>
                    <td className="metric-value">
                      {n === 'reactive' ? `${fmt(e.sla_violation_rate.mean)}%` : eq != null ? `${fmt(eq)}%` : <span className="text-muted">out of range</span>}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="text-muted" style={{ fontSize: 12, marginTop: 10 }}>
          Unmet demand = share of 5-minute steps where demand exceeded capacity on any resource.
          "Unmet at reactive's cost" interpolates each scheduler's cost/unmet curve (over all targets) at the
          capacity reactive uses for this target, so schedulers that simply buy more capacity get no credit.
        </div>
      </div>

      {/* ── Significance tests ───────────────────────────────── */}
      {tests.length > 0 && (
        <div className="card">
          <div className="section-title">Paired tests across VMs (this delay and target)</div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Comparison</th><th>Metric</th><th>Mean A</th><th>Mean B</th><th>A lower on</th><th>B lower on</th><th>p (Holm)</th></tr>
              </thead>
              <tbody>
                {tests.map(([key, t]) => (
                  <tr key={key}>
                    <td style={{ fontSize: 12 }}><strong>A</strong> {schedulerLabel(t.a)}<br /><strong>B</strong> {schedulerLabel(t.b)}</td>
                    <td>{t.metric === 'sla_violation_rate' ? 'unmet demand %' : 'avg capacity'}</td>
                    <td className="metric-value">{fmt(t.mean_a)}</td>
                    <td className="metric-value">{fmt(t.mean_b)}</td>
                    <td>{t.a_lower_vms} VMs</td>
                    <td>{t.b_lower_vms} VMs</td>
                    <td className={`mono ${t.p_holm != null && t.p_holm < 0.05 ? 'text-good' : ''}`}>{fmtP(t.p_holm)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* ── Figures ──────────────────────────────────────────── */}
      {data.figures?.length > 0 && (
        <div className="card">
          <div className="section-title">Figures (also saved in outputs/experiments/ for the report)</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
            {data.figures.map(f => (
              <figure key={f}>
                <img className="figure" src={mlAPI.figureUrl(f)} alt={FIGURES[f] || f} />
                <figcaption className="text-muted" style={{ fontSize: 12, marginTop: 6 }}>{FIGURES[f] || f}</figcaption>
              </figure>
            ))}
          </div>
        </div>
      )}

      <ValidationCard />

      {!data.forecast && <Empty>No forecast results in the summary.</Empty>}
    </div>
  );
}
