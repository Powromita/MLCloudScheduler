// src/pages/ReportPage.jsx — one printable page with the study's results (Print / Save as PDF)
import { useEffect, useState } from 'react';
import { mlAPI } from '../services/api';
import {
  ALL_MODELS, MODEL_META, ablationRows, fmt, fmtP, fmtPct, schedulerLabel,
} from '../constants/modelConfig';
import { Callout, Loading, PageHeader, RoleBadge } from '../components/ui';
import PerResourceAccuracy from '../components/PerResourceAccuracy';

const ci = (pair, d = 2) => (pair && pair[0] != null ? `[${fmt(pair[0], d)}, ${fmt(pair[1], d)}]` : '');
const FIGURES = [
  ['fig_pareto.png', 'Cost (average capacity) vs unmet demand across target utilisations, averaged over VMs.'],
  ['fig_mae_by_horizon.png', 'Forecast error by horizon (5 to 25 minutes ahead).'],
  ['fig_skill_by_vm.png', 'Skill vs persistence on each VM.'],
];

function SchedulingTable({ block, target, selected }) {
  const names = ['reactive', 'predictive:persistence+margin', `predictive:${selected}`,
                 `predictive:${selected}+margin`, 'oracle'].filter(n => block?.[n]?.[target]);
  return (
    <table>
      <thead><tr><th>Scheduler</th><th>Unmet demand</th><th>95% CI</th><th>Avg capacity</th></tr></thead>
      <tbody>
        {names.map(n => {
          const e = block[n][target];
          return (
            <tr key={n}>
              <td>{schedulerLabel(n)}</td>
              <td className="metric-value">{fmt(e.sla_violation_rate.mean)}%</td>
              <td className="mono">{ci(e.sla_violation_rate.ci95)}</td>
              <td className="metric-value">{fmt(e.avg_capacity.mean)}</td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export default function ReportPage() {
  const [results, setResults] = useState(null);
  const [status, setStatus] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.allSettled([mlAPI.experimentResults(), mlAPI.status()]).then(([r, s]) => {
      if (r.status === 'fulfilled') setResults(r.value.data);
      if (s.status === 'fulfilled') setStatus(s.value.data);
      setLoading(false);
    });
  }, []);

  if (loading) return <Loading />;
  if (!results?.available) {
    return (
      <div>
        <PageHeader title="Report" />
        <Callout tone="warn">No experiment results yet. Run <code className="mono">make experiments</code> first.</Callout>
      </div>
    );
  }

  const meta = results.meta || {};
  const selected = meta.selected_model || status?.meta?.selected_model || 'gbr';
  const target = String(meta.default_target);
  const ablation = ablationRows(results.ablation);
  const lstmTraining = status?.lstm?.extra_info?.training;

  return (
    <div className="report">
      <div className="no-print" style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 12 }}>
        <button className="btn btn-primary" onClick={() => window.print()}>Print / Save as PDF</button>
      </div>

      <PageHeader
        title="ML-Based Adaptive Cloud Resource Scheduling"
        subtitle={`Results on the held-out test periods of ${meta.n_vms} Bitbrains VMs`}
      />

      <div className="card">
        <div className="section-title">Research question</div>
        <div className="prose">
          <p>
            Can short-term forecasts of CPU, memory, network and disk demand let an autoscaler provision
            capacity before load arrives, and so leave less demand unmet than a reactive autoscaler at the
            same cost? The proposed forecaster is a CNN-BiLSTM with temporal attention.
          </p>
        </div>
      </div>

      <div className="card">
        <div className="section-title">Method</div>
        <div className="prose">
          <ul>
            <li>Data: Bitbrains GWA-T-12 fastStorage traces, 5-minute samples, four resources on a 0–100 scale.</li>
            <li>Every VM is split in time order: 70% train, 10% validation, 20% test. Only test numbers are reported.</li>
            <li>
              The CNN-BiLSTM and GBR train on VM 193 plus a separate pool of VMs
              {lstmTraining?.train_vms ? ` (${lstmTraining.train_vms} VMs in total)` : ''}; evaluation uses
              {` ${meta.n_vms}`} VMs, all but one never trained on.
            </li>
            <li>Baselines: persistence and moving average (naive), GBR and ARIMA; plus an adaptive CNN-BiLSTM + GBR ensemble.</li>
            <li>
              Statistics: one sample per VM; 95% bootstrap confidence intervals; paired Wilcoxon tests with
              Holm correction. Schedulers share one sizing rule and start-up delay; an oracle gives the upper bound.
            </li>
          </ul>
        </div>
      </div>

      <div className="card">
        <div className="section-title">Forecast accuracy (MAE in percentage points, 5-step horizon)</div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Model</th><th>MAE</th><th>95% CI</th><th>Skill vs persistence</th><th>Beats persistence</th><th>p (Holm)</th></tr>
            </thead>
            <tbody>
              {ALL_MODELS.filter(m => results.forecast?.[m]).map(m => {
                const f = results.forecast[m];
                return (
                  <tr key={m}>
                    <td>{MODEL_META[m].label} <RoleBadge model={m} /></td>
                    <td className="metric-value">{fmt(f.mae_mean, 3)}</td>
                    <td className="mono">{ci(f.mae_ci95)}</td>
                    <td className="metric-value">{m === 'persistence' ? '—' : fmtPct(f.skill_mean)}</td>
                    <td>{m === 'persistence' ? '—' : `${f.beats_persistence_vms} / ${meta.n_vms}`}</td>
                    <td className="mono">{m === 'persistence' ? '—' : fmtP(f.p_vs_persistence_holm)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="card">
        <div className="section-title">Per-resource accuracy</div>
        <PerResourceAccuracy forecast={results.forecast} showChart={false} />
      </div>

      {ablation.length > 0 && (
        <div className="card">
          <div className="section-title">CNN-BiLSTM ablation (one component removed at a time)</div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Variant</th><th>Test MAE</th><th>95% CI</th><th>Skill</th><th>Beats persistence</th><th>Δ vs full</th></tr></thead>
              <tbody>
                {ablation.map(v => (
                  <tr key={v.name}>
                    <td>{v.description}</td>
                    <td className="metric-value">{fmt(v.test_mae_mean, 3)}</td>
                    <td className="mono">{ci(v.test_mae_ci95)}</td>
                    <td className="metric-value">{fmtPct(v.skill_mean)}</td>
                    <td>{v.beats_persistence_vms} / {v.n_vms}</td>
                    <td className="metric-value">{v.name === 'full' ? '—' : fmt(v.delta_mae, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="card">
        <div className="section-title">
          Scheduling at a {Math.round(Number(target) * 100)}% target utilisation (unmet demand = % of steps with demand above capacity)
        </div>
        <div className="grid-2">
          {(meta.delays || []).map(d => (
            <div key={d} className="table-wrap">
              <div style={{ fontWeight: 700, marginBottom: 6 }}>Start-up delay {d * (meta.step_minutes || 5)} min</div>
              <SchedulingTable block={results.scheduling?.[d]} target={target} selected={selected} />
            </div>
          ))}
        </div>
      </div>

      {results.figures?.length > 0 && (
        <div className="card">
          <div className="section-title">Figures</div>
          {FIGURES.filter(([f]) => results.figures.includes(f)).map(([f, caption]) => (
            <figure key={f} style={{ marginBottom: 20 }}>
              <img className="figure" src={mlAPI.figureUrl(f)} alt={caption} />
              <figcaption className="text-muted" style={{ fontSize: 12, marginTop: 6 }}>{caption}</figcaption>
            </figure>
          ))}
        </div>
      )}

      <div className="card">
        <div className="section-title">Limitations</div>
        <div className="prose">
          <ul>
            <li>Simulation, not a live cluster: the capacity model, unit size and start-up delay are simplifications.</li>
            <li>One dataset at 5-minute resolution; sub-minute bursts are invisible.</li>
            <li>The learned models train on a limited pool of VMs; more data would help the deep model most.</li>
            <li>CPU drives most scaling decisions; memory, network and disk are low on most VMs.</li>
            <li>Unmet demand counts steps, not the size of the shortfall or request latency.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
